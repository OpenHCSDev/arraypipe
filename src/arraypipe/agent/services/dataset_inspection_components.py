from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from arraypipe.axes.axis_declarations import Axis, AxisFamily
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import MetadataComponentValueSet

from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionBounds,
    DatasetInspectionComponentSummary,
    DatasetInspectionComponentValue,
    DatasetInspectionValueSource,
)
from polystore.constants import Backend

_DATASET_METADATA_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)


class DatasetInspectionBackendProjection:
    """Project backend declarations to stable string names."""

    @staticmethod
    def names(backends: Sequence[Backend]) -> tuple[str, ...]:
        return tuple(backend.value for backend in backends)


@dataclass(frozen=True)
class DatasetInspectionComponentEntrySet:
    """Nominal value set for one declared axis axis."""

    component: type[Axis]
    values: tuple[DatasetInspectionComponentValue, ...] = ()

    @classmethod
    def empty(
        cls,
        component: type[Axis],
    ) -> DatasetInspectionComponentEntrySet:
        return cls(component=component)

    @classmethod
    def parsed(
        cls,
        component: type[Axis],
        keys: tuple[str, ...],
    ) -> DatasetInspectionComponentEntrySet:
        return cls(
            component=component,
            values=tuple(
                DatasetInspectionComponentValue(
                    key=key,
                    declared_in_metadata=False,
                    observed_in_filenames=True,
                )
                for key in keys
            ),
        )

    @classmethod
    def metadata(
        cls,
        component: type[Axis],
        values: Mapping[str, str | None],
    ) -> DatasetInspectionComponentEntrySet:
        return cls(
            component=component,
            values=tuple(
                DatasetInspectionComponentValue(
                    key=str(key),
                    label=None if value is None else str(value),
                    declared_in_metadata=True,
                    observed_in_filenames=False,
                )
                for key, value in values.items()
            ),
        )

    def keys(self) -> tuple[str, ...]:
        return tuple(value.key for value in self.values)

    def contains(self, key: str) -> bool:
        return any(value.key == key for value in self.values)

    def label_for(self, key: str) -> str | None:
        for value in self.values:
            if value.key == key:
                return value.label
        return None


@dataclass(frozen=True)
class DatasetInspectionComponentCollection:
    """Nominal collection of all inspected declared axis value sets."""

    entries: tuple[DatasetInspectionComponentEntrySet, ...]

    @classmethod
    def empty(cls) -> DatasetInspectionComponentCollection:
        return cls(
            tuple(
                DatasetInspectionComponentEntrySet.empty(component)
                for component in AxisFamily.active().axes
            )
        )

    def for_component(
        self,
        component: type[Axis],
    ) -> DatasetInspectionComponentEntrySet:
        for entry in self.entries:
            if entry.component is component:
                return entry
        return DatasetInspectionComponentEntrySet.empty(component)


class DatasetInspectionComponentMetadataAccess:
    """Read component maps through the dataset metadata handler contract."""

    def collect(
        self,
        metadata_handler: MetadataHandler,
        dataset_path: Path,
    ) -> DatasetInspectionComponentCollection:
        return DatasetInspectionMetadataComponentProjection.from_value_set(
            metadata_handler.at(dataset_path).component_value_set()
        )


class DatasetInspectionMetadataComponentProjection:
    """Project the dataset metadata value set into inspection component entries."""

    @staticmethod
    def from_value_set(
        component_values: MetadataComponentValueSet,
    ) -> DatasetInspectionComponentCollection:
        return DatasetInspectionComponentCollection(
            tuple(
                DatasetInspectionComponentEntrySet.metadata(component, values)
                if (values := component_values._component_values.value_for(component))
                is not None
                else DatasetInspectionComponentEntrySet.empty(component)
                for component in AxisFamily.active().axes
            )
        )


class DatasetInspectionComponentSummaryBuilder:
    """Merge metadata component maps with values observed in filenames."""

    def build(
        self,
        *,
        metadata_values: DatasetInspectionComponentCollection,
        parsed_values: DatasetInspectionComponentCollection,
        bounds: DatasetInspectionBounds,
    ) -> tuple[DatasetInspectionComponentSummary, ...]:
        summaries: list[DatasetInspectionComponentSummary] = []
        for component in AxisFamily.active().axes:
            metadata_entries = metadata_values.for_component(component)
            parsed_entries = parsed_values.for_component(component)
            keys = tuple(
                sorted(
                    set(metadata_entries.keys()) | set(parsed_entries.keys()),
                    key=DatasetInspectionComponentSort.key,
                )
            )
            values = tuple(
                DatasetInspectionComponentValue(
                    key=key,
                    label=metadata_entries.label_for(key),
                    declared_in_metadata=metadata_entries.contains(key),
                    observed_in_filenames=parsed_entries.contains(key),
                )
                for key in keys[: bounds.max_component_values]
            )
            summaries.append(
                DatasetInspectionComponentSummary(
                    component=component.name,
                    source=self._source(metadata_entries, parsed_entries),
                    count=len(keys),
                    values=values,
                    truncated_value_count=max(0, len(keys) - len(values)),
                )
            )
        return tuple(summaries)

    @staticmethod
    def _source(
        metadata_entries: DatasetInspectionComponentEntrySet,
        parsed_entries: DatasetInspectionComponentEntrySet,
    ) -> DatasetInspectionValueSource:
        if metadata_entries.values and parsed_entries.values:
            return DatasetInspectionValueSource.METADATA_AND_PARSED_FILENAMES
        if metadata_entries.values:
            return DatasetInspectionValueSource.METADATA
        if parsed_entries.values:
            return DatasetInspectionValueSource.PARSED_FILENAMES
        return DatasetInspectionValueSource.UNAVAILABLE


class DatasetInspectionComponentSort:
    """Stable sort key for component values."""

    @staticmethod
    def key(value: str) -> tuple[int, int | str]:
        if value.isdigit():
            return (0, int(value))
        return (1, value)
