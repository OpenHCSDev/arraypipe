"""Lightweight dataset file inventory declarations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, ClassVar, TypeVar

from python_introspect import RegisteredClassChoices

from arraypipe.axes.component_filters import ComponentFilters
from arraypipe.registry import KeyedAutoRegistry
from arraypipe.util.jsonable import JsonableTypeMeta


InventoryResultT = TypeVar("InventoryResultT")


class DatasetFileKind(str, Enum):
    """Kind of file exposed by a dataset inventory."""

    IMAGE = "image"
    RESULT = "result"

    @property
    def is_image(self) -> bool:
        return self is DatasetFileKind.IMAGE

    @property
    def is_result(self) -> bool:
        return self is DatasetFileKind.RESULT

    def streamable_image_path(
        self,
        *,
        key: str,
        full_path: str | None,
        is_image_path: Callable[[str], bool],
        require_image_path: Callable[[str], object],
    ) -> str | None:
        """Resolve streamable image address for a record of this kind."""
        if self is DatasetFileKind.IMAGE:
            return key
        path = full_path or key
        if is_image_path(path):
            require_image_path(path)
            return path
        return None

    def streamable_roi_path(
        self,
        *,
        key: str,
        full_path: str | None,
        roi_stream_path: Callable[[str | None, str], str | None],
    ) -> str | None:
        """Resolve streamable ROI address for a record of this kind."""
        if self is DatasetFileKind.RESULT:
            return roi_stream_path(full_path, key)
        return None

    def result_file_record(
        self,
        *,
        relative_path: str,
        full_path: str,
        file_format: object,
        metadata: object,
        record_cls: type[InventoryResultT],
    ) -> InventoryResultT | None:
        """Build a previewable result-file record when this kind is ``RESULT``."""
        if self is not DatasetFileKind.RESULT:
            return None
        return record_cls(
            relative_path=relative_path,
            full_path=full_path,
            file_format=file_format,
            metadata=metadata,
        )


class DatasetFileSelection(
    KeyedAutoRegistry,
    metaclass=JsonableTypeMeta,
    registry_key="name",
):
    """Which kinds of dataset file a query or stream reads.

    Each selection is a subclass; ``name`` is its spelling in tool arguments.
    """

    name: ClassVar[str | None]
    kinds: ClassVar[tuple[DatasetFileKind, ...]] = ()
    """The record kinds this selection admits."""

    @classmethod
    def to_jsonable(cls) -> str:
        if cls.name is None:
            raise TypeError(f"{cls.__name__} is abstract and has no wire name.")
        return cls.name

    @staticmethod
    def named(name: str) -> type[DatasetFileSelection]:
        """The selection spelled ``name`` in tool arguments."""
        selection = DatasetFileSelection.__registry__.get(name)
        if selection is None:
            raise ValueError(
                f"Dataset file kind must be one of {DatasetFileSelection.names()}; "
                f"received {name!r}."
            )
        return selection

    @staticmethod
    def members() -> tuple[type[DatasetFileSelection], ...]:
        return tuple(DatasetFileSelection.__registry__.values())

    @staticmethod
    def names() -> str:
        """The spellings, as a CLI metavar."""
        return "{" + ",".join(DatasetFileSelection.__registry__) + "}"

    @classmethod
    def admits(cls, kind: DatasetFileKind) -> bool:
        return kind in cls.kinds

    @classmethod
    def only(cls, kind: DatasetFileKind) -> bool:
        return cls.kinds == (kind,)


class ImageFileSelection(DatasetFileSelection):
    name = "image"
    kinds = (DatasetFileKind.IMAGE,)


class ResultFileSelection(DatasetFileSelection):
    name = "result"
    kinds = (DatasetFileKind.RESULT,)


class AllFileSelection(DatasetFileSelection):
    name = "all"
    kinds = tuple(DatasetFileKind)


DatasetFileSelectionField = Annotated[
    type[DatasetFileSelection],
    RegisteredClassChoices(DatasetFileSelection),
]
"""A request field holding one selection, spelled by its registry key."""


@dataclass(frozen=True, kw_only=True)
class DatasetFileQueryPaginationFields:
    """Shared substring filter and pagination bounds for dataset file queries."""

    path_contains: str | None = None
    offset: int = 0
    limit: int = 50


@dataclass(frozen=True, slots=True)
class DatasetFileInventoryQuery(DatasetFileQueryPaginationFields):
    """Bounded filter over unified dataset file records."""

    kinds: tuple[DatasetFileKind, ...] = ()
    component_filters: ComponentFilters = ComponentFilters()

    def normalized(self) -> DatasetFileInventoryQuery:
        return DatasetFileInventoryQuery(
            kinds=self.kinds,
            path_contains=self.path_contains,
            component_filters=self.component_filters,
            offset=max(0, int(self.offset)),
            limit=max(0, int(self.limit)),
        )

    def matches_paths(self, paths) -> bool:
        """Whether any candidate path matches this query's substring filter."""
        if not self.path_contains:
            return True
        needle = self.path_contains.lower()
        haystack = " ".join(path.lower() for path in paths if path is not None)
        return needle in haystack
