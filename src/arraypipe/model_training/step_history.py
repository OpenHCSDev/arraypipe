"""Persistent numeric-step lookup beside immutable traversal-ordered record histories."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Self, Generic, TypeVar

from arraypipe.model_training.record_history import HistoryExtent, HistorySummary, HistorySummarySource, RecordHistory, StepRecord


T = TypeVar("T", bound=StepRecord)


@dataclass(frozen=True)
class StepHistory(HistorySummarySource[T]):
    """Persistent numeric lookup; members are empty indexes or populated AVL nodes.

    Equal-step records retain arrival order. Captured members never refer to a mutable
    owner, so later appends and replacing a file cannot alter an earlier selection.
    """

    @staticmethod
    def empty() -> StepHistory[T]:
        return _EmptyStepHistory[T]()

    @abstractmethod
    def appended(self, record: T) -> StepHistory[T]: ...

    @abstractmethod
    def _first_extent(self) -> HistoryExtent[T]: ...

    @abstractmethod
    def _last_extent(self) -> HistoryExtent[T]: ...

    @abstractmethod
    def at_or_before(self, cap: int) -> HistoryExtent[T]: ...

    def first(self, cap: int | None = None) -> HistoryExtent[T]:
        earliest = self._first_extent()
        if cap is None or not earliest.size:
            return earliest
        return earliest if earliest.record_at(0).step <= cap else HistoryExtent[T].empty()

    def last(self, cap: int | None = None) -> HistoryExtent[T]:
        return self._last_extent() if cap is None else self.at_or_before(cap)

    @abstractmethod
    def summary_after(self, step: int, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]: ...

    @abstractmethod
    def at(self, step: int) -> HistoryExtent[T]: ...

    def after(self, step: int) -> _StepsAfter[T]:
        return _StepsAfter(self, step)


@dataclass(frozen=True, slots=True)
class _StepNode(StepHistory[T]):
    step: int
    records: HistoryExtent[T]
    left: _StepNode[T] | None = None
    right: _StepNode[T] | None = None
    height: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'height', 1 + max(self.left.height if self.left else 0, self.right.height if self.right else 0))

    @property
    def balance(self) -> int:
        return (self.left.height if self.left else 0) - (self.right.height if self.right else 0)

    def rotate_left(self) -> _StepNode[T]:
        right = self.right
        assert right is not None
        return _StepNode(right.step, right.records, _StepNode(self.step, self.records, self.left, right.left), right.right)

    def rotate_right(self) -> _StepNode[T]:
        left = self.left
        assert left is not None
        return _StepNode(left.step, left.records, left.left, _StepNode(self.step, self.records, left.right, self.right))

    def balanced(self) -> _StepNode[T]:
        if self.balance > 1:
            left = self.left
            assert left is not None
            if left.balance < 0:
                return _StepNode(self.step, self.records, left.rotate_left(), self.right).rotate_right()
            return self.rotate_right()
        if self.balance < -1:
            right = self.right
            assert right is not None
            if right.balance > 0:
                return _StepNode(self.step, self.records, self.left, right.rotate_right()).rotate_left()
            return self.rotate_left()
        return self

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        result = self.records.summary(summary_type)
        if self.left is not None:
            result = self.left.summary(summary_type).merged_with(result)
        if self.right is not None:
            result = result.merged_with(self.right.summary(summary_type))
        return result

    def summary_after(self, step: int, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        if self.step <= step:
            return self.right.summary_after(step, summary_type) if self.right else summary_type.from_records(())
        result = self.records.summary(summary_type)
        if self.left is not None:
            result = self.left.summary_after(step, summary_type).merged_with(result)
        if self.right is not None:
            result = result.merged_with(self.right.summary(summary_type))
        return result

    def appended(self, record: T) -> _StepNode[T]:
        step = record.step
        if step == self.step:
            return _StepNode(step, self.records.appended(record), self.left, self.right)
        if step < self.step:
            left = self.left.appended(record) if self.left else _StepNode(step, HistoryExtent[T].empty().appended(record))
            return _StepNode(self.step, self.records, left, self.right).balanced()
        right = self.right.appended(record) if self.right else _StepNode(step, HistoryExtent[T].empty().appended(record))
        return _StepNode(self.step, self.records, self.left, right).balanced()

    def _first_extent(self) -> HistoryExtent[T]:
        return self.left._first_extent() if self.left else self.records

    def _last_extent(self) -> HistoryExtent[T]:
        return self.right._last_extent() if self.right else self.records

    def at_or_before(self, cap: int) -> HistoryExtent[T]:
        if self.step > cap:
            return self.left.at_or_before(cap) if self.left else HistoryExtent[T].empty()
        if self.right is not None:
            later = self.right.at_or_before(cap)
            if later.size:
                return later
        return self.records

    def at(self, step: int) -> HistoryExtent[T]:
        if self.step == step:
            return self.records
        child = self.left if step < self.step else self.right
        return child.at(step) if child else HistoryExtent[T].empty()


@dataclass(frozen=True)
class _EmptyStepHistory(StepHistory[T]):
    def appended(self, record: T) -> _StepNode[T]:
        return _StepNode(record.step, HistoryExtent[T].empty().appended(record))

    def _first_extent(self) -> HistoryExtent[T]:
        return HistoryExtent[T].empty()

    def _last_extent(self) -> HistoryExtent[T]:
        return HistoryExtent[T].empty()

    def at_or_before(self, cap: int) -> HistoryExtent[T]:
        return HistoryExtent[T].empty()

    def at(self, step: int) -> HistoryExtent[T]:
        return HistoryExtent[T].empty()

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        return summary_type.from_records(())

    def summary_after(self, step: int, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        return summary_type.from_records(())


@dataclass(frozen=True)
class _StepsAfter(HistorySummarySource[T]):
    """An immutable exclusive lower-bound view of an existing numeric-step index."""

    source: StepHistory[T]
    step: int

    def _make_summary(self, summary_type: type[HistorySummary[T]]) -> HistorySummary[T]:
        return self.source.summary_after(self.step, summary_type)


@dataclass(frozen=True)
class StepIndexedExtent(HistoryExtent[T]):
    steps: StepHistory[T] = field(default_factory=StepHistory[T].empty)

    def appended(self, record: T) -> Self:
        return replace(super().appended(record), steps=self.steps.appended(record))


class StepIndexedHistory(RecordHistory[T]):
    """Traversal order and numeric step lookup advance through the same immutable extent."""

    _current: StepIndexedExtent[T]

    @staticmethod
    def initial_extent() -> StepIndexedExtent[T]:
        return StepIndexedExtent[T].empty()

    capture: Callable[[], StepIndexedExtent[T]]
