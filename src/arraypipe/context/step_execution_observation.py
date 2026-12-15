"""Step execution observation: saved outputs from one pipeline step."""

from __future__ import annotations


from abc import ABC, abstractmethod

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.util.post_execute import HookObservations, PostExecuteHook






class ObservationMetadataTarget(ABC):
    """Nominal base for metadata target keys recorded in StepExecutionObservation."""

    dataset_root: Path
    artifact_materializations: object


class SourceProjectionObservationEntries(ABC):
    """Nominal base for execution-ordered source projection observations."""

    @classmethod
    @abstractmethod
    def combine(
        cls,
        observations: Iterable[SourceProjectionObservationEntries],
        /,
    ) -> SourceProjectionObservationEntries:
        """Combine observations in execution order."""


@dataclass(frozen=True)
class StepExecutionObservation:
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
        ObservationMetadataTarget, SourceProjectionObservationEntries
    ] = field(default_factory=dict)

    def __post_init__(self) -> None:
        projections = dict(self.source_projection_entries_by_target)
        if projections:
            for target, entries in projections.items():
                if target.artifact_materializations:
                    raise ValueError(
                        "Persisted source projection observations cannot retain image materializations."
                    )
                if not isinstance(entries, SourceProjectionObservationEntries):
                    raise TypeError(
                        "Persisted source projection observations require typed projection entries."
                    )
        object.__setattr__(
            self, "source_projection_entries_by_target", MappingProxyType(projections)
        )

    @property
    def is_empty(self) -> bool:
        """Whether this completed output carrier has no facts to transport."""
        return not (
            self.materialized_locations_by_address
            or self.runtime_export_paths
            or self.hook_observations
            or self.sample_numbers_by_export_path
            or self.source_projection_entries_by_target
        )

    @classmethod
    def empty(cls) -> StepExecutionObservation:
        return cls(MappingProxyType({}))

    @classmethod
    def combine(
        cls, observations: Iterable[StepExecutionObservation]
    ) -> StepExecutionObservation:
        locations: dict = {}
        paths: list = []
        hook_observations: list = []
        sample_numbers: dict = {}
        source_projections: dict = {}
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

        combined_projections: dict = {}
        if source_projections:
            combined_projections = {
                target: type(entries[0]).combine(entries)
                for target, entries in source_projections.items()
            }

        return cls(
            MappingProxyType(locations),
            tuple(dict.fromkeys(paths)),
            PostExecuteHook.combine_all(hook_observations),
            MappingProxyType(sample_numbers),
            MappingProxyType(combined_projections),
        )
