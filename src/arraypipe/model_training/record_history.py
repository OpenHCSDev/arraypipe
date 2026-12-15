"""Append-only records with immutable, structurally shared snapshots."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from operator import index as integer_index
from typing import Self, SupportsIndex, cast, overload, Generic, TypeVar


_BLOCK_SIZE = 32


class StepRecord:
    """A record whose step is a numeric training-step identity."""

    step: int


T = TypeVar("T")


class HistorySummary(ABC, Generic[T]):
    """An ordered, composable projection of immutable history records.

    Merging must preserve traversal order and must not revisit retained records. Numerical
    reductions need their own equivalence proof; ordinary floating-point sums are not associative.
    """

    @classmethod
    @abstractmethod
    def from_records(cls, records: Iterable[T]) -> Self: ...

    @abstractmethod
    def merged_with(self, later: Self) -> Self: ...

    @classmethod
    def of(cls, records: Sequence[T]) -> Self:
        """Admit ordinary in-process sequences or an already captured persistent history."""
        return cls.of_source(HistorySnapshot[T].of_records(records))

    @classmethod
    def of_source(cls, source: HistorySummarySource[T]) -> Self:
        # The cache builds each value with its class key, preserving this factory's Self.
        return cast(Self, source.summary(cls))


class HistorySummarySource(ABC, Generic[T]):
    """Immutable nodes own their projections; wrappers and clocks do not invalidate them."""

    @cached_property
    def _summaries(self) -> dict[type[HistorySummary[T]], HistorySummary[T]]:
        return {}

    def summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        summaries = self._summaries
        if summary_type not in summaries:
            summaries[summary_type] = self._make_summary(summary_type)
        return summaries[summary_type]

    @abstractmethod
    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]: ...


class _RecordTree(HistorySummarySource[T]):
    @property
    @abstractmethod
    def size(self) -> int: ...

    @abstractmethod
    def record_at(self, position: int) -> T: ...

    @abstractmethod
    def expand(self, remaining: list[_RecordTree[T]]) -> Iterator[T]: ...

    def __iter__(self) -> Iterator[T]:
        remaining = [self]
        while remaining:
            yield from remaining.pop().expand(remaining)


@dataclass(frozen=True, slots=True)
class _RecordBlock(_RecordTree[T]):
    records: tuple[T, ...]

    @property
    def size(self) -> int:
        return len(self.records)

    def record_at(self, position: int) -> T:
        return self.records[position]

    def expand(self, _remaining: list[_RecordTree[T]]) -> Iterator[T]:
        return iter(self.records)

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        return summary_type.from_records(self.records)


@dataclass(frozen=True, slots=True)
class _JoinedRecords(_RecordTree[T]):
    left: _RecordTree[T]
    right: _RecordTree[T]
    _size: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, '_size', self.left.size + self.right.size)

    @property
    def size(self) -> int:
        return self._size

    def record_at(self, position: int) -> T:
        if position < self.left.size:
            return self.left.record_at(position)
        return self.right.record_at(position - self.left.size)

    def expand(self, remaining: list[_RecordTree[T]]) -> Iterator[T]:
        remaining.extend((self.right, self.left))
        return iter(())

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        return self.left.summary(summary_type).merged_with(self.right.summary(summary_type))


@dataclass(frozen=True, slots=True)
class HistoryExtent(HistorySummarySource[T]):
    """A captured forest and partial block; neither points back to a mutable owner."""

    size: int
    forest: tuple[_RecordTree[T], ...]
    tail: tuple[T, ...]

    @classmethod
    def empty(cls) -> Self:
        return cls(0, (), ())

    def appended(self, record: T) -> Self:
        tail = (*self.tail, record)
        forest = self.forest
        if len(tail) == _BLOCK_SIZE:
            tree: _RecordTree[T] = _RecordBlock(tail)
            remaining = list(forest)
            while remaining and remaining[-1].size == tree.size:
                tree = _JoinedRecords(remaining.pop(), tree)
            forest = (*remaining, tree)
            tail = ()
        return replace(self, size=self.size + 1, forest=forest, tail=tail)

    def record_at(self, position: int) -> T:
        for tree in self.forest:
            if position < tree.size:
                return tree.record_at(position)
            position -= tree.size
        return self.tail[position]

    def __iter__(self) -> Iterator[T]:
        for tree in self.forest:
            yield from tree
        yield from self.tail

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        result = summary_type.from_records(())
        for tree in self.forest:
            result = result.merged_with(tree.summary(summary_type))
        return result.merged_with(summary_type.from_records(self.tail))


class RecordHistory(Generic[T]):
    """Append into bounded blocks and a binary forest, never recopying retained rows.

    Full equal-sized trees merge like carries in a binary counter. Captures share immutable
    roots; retaining an old capture neither reveals nor retains subsequently appended records.
    """

    def __init__(self) -> None:
        self._current: HistoryExtent[T] = self.initial_extent()

    @staticmethod
    def initial_extent() -> HistoryExtent[T]:
        return HistoryExtent[T].empty()

    def append(self, record: T) -> None:
        self._current = self._current.appended(record)

    def capture(self) -> HistoryExtent[T]:
        return self._current


@dataclass(frozen=True, eq=False)
class HistorySnapshot(HistorySummarySource[T], Sequence[T]):
    """Immutable extents in caller order; capture visits owners, not retained rows."""

    _extents: tuple[HistoryExtent[T], ...]
    _ends: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        end = 0
        ends: list[int] = []
        for extent in self._extents:
            end += extent.size
            ends.append(end)
        object.__setattr__(self, '_ends', tuple(ends))

    @staticmethod
    def initial_history() -> RecordHistory[T]:
        return RecordHistory[T]()

    @classmethod
    def of_records(cls, records: Sequence[T]) -> Self:
        """Keep captured inputs; build one immutable view for an ordinary sequence."""
        if isinstance(records, cls):
            return records
        history = cls.initial_history()
        for record in records:
            history.append(record)
        return cls.capture((history,))

    @classmethod
    def capture(cls, histories: Iterable[RecordHistory[T]]) -> Self:
        return cls(tuple(history.capture() for history in histories))

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        if not self._extents:
            return summary_type.from_records(())
        extents = iter(self._extents)
        result = next(extents).summary(summary_type)
        for extent in extents:
            result = result.merged_with(extent.summary(summary_type))
        return result

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __iter__(self) -> Iterator[T]:
        for extent in self._extents:
            yield from extent

    @overload
    def __getitem__(self, position: SupportsIndex) -> T: ...

    @overload
    def __getitem__(self, position: slice) -> tuple[T, ...]: ...

    def __getitem__(self, position: SupportsIndex | slice) -> T | tuple[T, ...]:
        try:
            offset = integer_index(position)
        except TypeError:
            start, stop, stride = cast(slice, position).indices(len(self))
            if (start, stop, stride) == (0, len(self), 1):
                return tuple(self)
            return tuple(self[i] for i in range(start, stop, stride))
        size = len(self)
        if offset < 0:
            offset += size
        if offset < 0 or offset >= size:
            raise IndexError('history snapshot index out of range')
        owner = bisect_right(self._ends, offset)
        offset -= self._ends[owner - 1] if owner else 0
        return self._extents[owner].record_at(offset)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, HistorySnapshot):
            if self._extents == other._extents:
                return True
            return len(self) == len(other) and all(
                a is b or a == b for a, b in zip(self, other, strict=True)
            )
        return tuple(self).__eq__(other)

    def __hash__(self) -> int:
        return hash(tuple(self))
