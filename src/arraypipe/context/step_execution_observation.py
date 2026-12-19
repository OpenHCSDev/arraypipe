"""Step execution observation: saved outputs from one pipeline step."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from functools import cached_property
from types import MappingProxyType
from typing import Self

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.util.post_execute import HookObservations, PostExecuteHook


class CombinableObservation(ABC):
    """Nominal contract for execution-order observation containers supporting combine()."""

    @classmethod
    @abstractmethod
    def combine(cls, observations: Iterable[Self], /) -> Self:
        """Combine observations in execution order into one immutable container."""


class ObservationMetadataTarget(ABC):
    """Nominal base for metadata target keys recorded in StepExecutionObservation."""

    dataset_root: Path
    artifact_materializations: tuple[object, ...] | bool | None


@dataclass(frozen=True)
class StepExecutionObservation(CombinableObservation):
    """Saved outputs and explicitly reused historical outputs from one step."""

    materialized_locations_by_address: Mapping[
        RuntimeArtifactAddress,
        tuple[RuntimeArtifactLocation, ...],
    ]

    runtime_export_paths: tuple[Path, ...] = field(default_factory=tuple)
    hook_observations: HookObservations = field(default_factory=dict)
    """What each post-execute hook observed, keyed by hook name."""
    sample_numbers_by_export_path: Mapping[Path, Mapping[str, tuple[int, ...]]] = field(
        default_factory=dict
    )

    source_projection_entries_by_target: Mapping[
        ObservationMetadataTarget, CombinableObservation
    ] = field(default_factory=dict)

    def __post_init__(self) -> None:
        projections = dict(self.source_projection_entries_by_target)
        if projections:
            for target in projections:
                if target.artifact_materializations:
                    raise ValueError(
                        "Persisted source projection observations cannot retain image materializations."
                    )
        object.__setattr__(
            self,
            "materialized_locations_by_address",
            MappingProxyType(dict(self.materialized_locations_by_address)),
        )
        object.__setattr__(
            self,
            "runtime_export_paths",
            tuple(self.runtime_export_paths),
        )
        object.__setattr__(
            self,
            "sample_numbers_by_export_path",
            MappingProxyType(
                {
                    path: MappingProxyType(
                        {
                            channel: tuple(numbers)
                            for channel, numbers in by_channel.items()
                        }
                    )
                    for path, by_channel in self.sample_numbers_by_export_path.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "source_projection_entries_by_target",
            MappingProxyType(projections),
        )

    @property
    def is_empty(self) -> bool:
        return (
            not self.materialized_locations_by_address
            and not self.runtime_export_paths
            and not self.hook_observations
            and not self.sample_numbers_by_export_path
            and not self.source_projection_entries_by_target
        )

    @classmethod
    def empty(cls) -> Self:
        return cls(MappingProxyType({}))

    @classmethod
    def combine(cls, observations: Iterable[Self], /) -> Self:
        locations: dict[RuntimeArtifactAddress, tuple[RuntimeArtifactLocation, ...]] = {}
        paths: list[Path] = []
        hook_observations: list[HookObservations] = []
        sample_numbers: dict[Path, Mapping[str, tuple[int, ...]]] = {}
        source_projections: dict[ObservationMetadataTarget, list[CombinableObservation]] = {}
        for observation in observations:
            for (
                address,
                values,
            ) in observation.materialized_locations_by_address.items():
                locations[address] = tuple(
                    {
                        location: location
                        for location in (*locations.get(address, ()), *values)
                    }.values()
                )
            paths.extend(observation.runtime_export_paths)
            hook_observations.append(observation.hook_observations)
            for path, numbers in observation.sample_numbers_by_export_path.items():
                if path in sample_numbers and sample_numbers[path] != numbers:
                    raise ValueError(
                        f"Export {path} has conflicting execution image-number owners."
                    )
                sample_numbers[path] = numbers
            for (
                target,
                entries,
            ) in observation.source_projection_entries_by_target.items():
                source_projections.setdefault(target, []).append(entries)

        combined_projections: dict[ObservationMetadataTarget, CombinableObservation] = {}
        if source_projections:
            combined_projections = {
                target: entries[0].combine(entries)
                for target, entries in source_projections.items()
            }

        return cls(
            MappingProxyType(locations),
            tuple(dict.fromkeys(paths)),
            PostExecuteHook.combine_all(hook_observations),
            MappingProxyType(sample_numbers),
            MappingProxyType(combined_projections),
        )

    @cached_property
    def export_axes_by_path(self) -> Mapping[Path, frozenset[str]]:
        """Index saved scopes once; explicit exporter numbering takes precedence."""
        axes: dict[Path, set[str]] = {}
        for address, locations in self.materialized_locations_by_address.items():
            for location in locations:
                axes.setdefault(Path(location.path), set()).add(address.key.scope.axis_id)
        for path, numbers in self.sample_numbers_by_export_path.items():
            axes[path] = set(numbers)
        return MappingProxyType({path: frozenset(values) for path, values in axes.items()})

    @cached_property
    def saved_table_shapes_by_path(self) -> Mapping[Path, tuple[tuple[str, ...], int]]:
        """The writer's table-shape observations, indexed once for every projection."""
        return MappingProxyType({
            Path(location.path): shape
            for locations in self.materialized_locations_by_address.values()
            for location in locations
            if (shape := location.saved_table_shape()) is not None
        })
