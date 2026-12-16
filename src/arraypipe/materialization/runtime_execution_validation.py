"""Validation primitives for runtime artifact execution state."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from arraypipe.artifact_store.runtime_artifact_records import StoredRuntimeValue
from arraypipe.materialization.runtime_export_models import (
    RuntimeExportExpectation,
    RuntimeExportObservation,
)
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.dataset_sources.source_matching import (
    SourceImageSetIdentityPolicy,
    source_component_metadata_items,
)
from arraypipe.dataset_sources.source_spatial_domain import SourceSpatialDomain
from arraypipe.array_steps.function_artifact_materialization_preview import runtime_artifact_materializations_from_records
from arraypipe.util.stated_types import require_stream_producer_identity

from polystore.streaming.identity import StreamProducerIdentity

from arraypipe.artifacts.kinds import ArtifactType
from pathlib import PurePosixPath
from arraypipe.materialization.core import materialization_is_empty
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier


def runtime_export_failures(
    expectation: RuntimeExportExpectation,
    observation: RuntimeExportObservation,
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[str, ...]:
    """Return validation failures for expected runtime artifact exports."""
    failures = list(
        _materialized_artifact_record_failures(
            expectation.output_specs,
            runtime_records_by_axis,
        )
    )
    if expectation.expects_table_files and not observation.table_outputs:
        failures.append("table artifact exports were expected but no table files exist")
    for path in observation.table_outputs:
        if not observation.table_headers_by_path[path]:
            failures.append(f"table output {path} has an empty header")
    if expectation.expects_table_files:
        failures.extend(
            _table_artifact_failures(
                expectation.table_output_specs,
                observation,
                runtime_records_by_axis,
            )
        )
    if expectation.expects_image_files and not observation.image_outputs:
        failures.append("image exports were expected but no image outputs exist")
    failures.extend(
        _file_bundle_failures(
            expectation.file_bundle_output_specs,
            observation,
            runtime_records_by_axis,
        )
    )
    return tuple(failures)


def _runtime_records_for_spec(
    spec: ArtifactSpec,
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[StoredRuntimeValue, ...]:
    return tuple(
        record
        for records in runtime_records_by_axis.values()
        for record in records
        if record.key.name == spec.name
        and record.key.artifact_type is spec.artifact_type
    )


def _runtime_records_for_specs(
    output_specs: tuple[ArtifactSpec, ...],
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[StoredRuntimeValue, ...]:
    return tuple(
        record
        for spec in output_specs
        for record in _runtime_records_for_spec(spec, runtime_records_by_axis)
    )


def _materialized_artifact_record_failures(
    output_specs: tuple[ArtifactSpec, ...],
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[str, ...]:
    return tuple(
        f"produced no runtime record for materialized artifact {spec.name!r} "
        f"({spec.artifact_type.value})"
        for spec in output_specs
        if not _runtime_records_for_spec(spec, runtime_records_by_axis)
    )


def _table_artifact_failures(
    output_specs: tuple[ArtifactSpec, ...],
    observation: RuntimeExportObservation,
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[str, ...]:
    failures: list[str] = []
    for record in _runtime_records_for_specs(output_specs, runtime_records_by_axis):
        matching_outputs = observation.matching_table_outputs(record)
        if not matching_outputs:
            failures.append(
                f"axis {record.key.scope.axis_id!r} produced table artifact "
                f"{record.key.name!r} ({record.key.artifact_type.value}) but no "
                "matching table output exists"
            )
            continue
        failures.extend(
            _table_row_count_failures(
                record,
                matching_outputs,
                observation.table_row_counts_by_path,
            )
        )
        failures.extend(
            _table_schema_field_failures(
                record,
                matching_outputs,
                observation.table_headers_by_path,
                observation.table_row_counts_by_path,
            )
        )
    return tuple(failures)


def _file_bundle_failures(
    output_specs: tuple[ArtifactSpec, ...],
    observation: RuntimeExportObservation,
    runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
) -> tuple[str, ...]:
    failures: list[str] = []
    for record in _runtime_records_for_specs(output_specs, runtime_records_by_axis):
        payload = record.materialization_payload()
        if type(payload) is not dict:
            failures.append(
                f"materialized file-bundle artifact {record.key.name!r} has "
                f"non-dict payload {type(payload).__name__}"
            )
            continue
        for relative_path in payload:
            normalized = _normalized_bundle_relative_path(relative_path)
            if normalized is None:
                failures.append(
                    f"materialized file-bundle artifact {record.key.name!r} has "
                    f"invalid relative output path {relative_path!r}"
                )
                continue
            if not any(
                _output_path_has_relative_suffix(path, normalized)
                for path in observation.output_files
            ):
                failures.append(
                    f"materialized file-bundle artifact {record.key.name!r} "
                    f"declared missing output path {normalized.as_posix()!r}"
                )
    return tuple(failures)


def _normalized_bundle_relative_path(value: object) -> PurePosixPath | None:
    if not isinstance(value, str) or not value:
        return None
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or str(path) in {"", "."} or ".." in path.parts:
        return None
    return path


def _output_path_has_relative_suffix(path: Path, relative_path: PurePosixPath) -> bool:
    expected_parts = relative_path.parts
    return (
        len(path.parts) >= len(expected_parts)
        and path.parts[-len(expected_parts) :] == expected_parts
    )


def _table_schema_field_failures(
    record: StoredRuntimeValue,
    table_outputs: tuple[Path, ...],
    headers_by_path: Mapping[Path, tuple[str, ...]],
    row_counts_by_path: Mapping[Path, int],
) -> tuple[str, ...]:
    expected_fields = record.key.artifact_type.expected_table_schema_fields(record)
    if not expected_fields:
        return ()

    failures: list[str] = []
    for path in table_outputs:
        if row_counts_by_path[path] == 0:
            continue
        missing_fields = _missing_schema_fields(
            headers_by_path[path],
            expected_fields,
        )
        if missing_fields:
            failures.append(
                f"table output {path} for artifact {record.key.name!r} is "
                f"missing schema fields {missing_fields!r}"
            )
    return tuple(failures)


def _table_row_count_failures(
    record: StoredRuntimeValue,
    table_outputs: tuple[Path, ...],
    row_counts_by_path: Mapping[Path, int],
) -> tuple[str, ...]:
    if materialization_is_empty(record.materialization_payload()):
        return ()
    return tuple(
        f"table output {path} has no data rows"
        for path in table_outputs
        if row_counts_by_path[path] == 0
    )


def _missing_schema_fields(
    header: tuple[str, ...],
    expected_fields: tuple[str, ...],
) -> tuple[str, ...]:
    normalized_header = {normalize_runtime_identifier(field) for field in header}
    return tuple(
        field
        for field in expected_fields
        if normalize_runtime_identifier(field) not in normalized_header
    )


RuntimeArtifactViewerComponentIdentity = tuple[tuple[str, str], ...]


def runtime_artifact_viewer_component_identity(
    metadata: Mapping[str, object],
) -> RuntimeArtifactViewerComponentIdentity:
    """Return nominal component coordinates from source or viewer metadata."""

    return tuple(
        (component.name, str(value))
        for component, value in source_component_metadata_items(metadata)
    )


@dataclass(frozen=True)
class RuntimeArtifactViewerPayloadExpectation:
    """Exact component and source-domain identity of one viewer payload."""

    components: RuntimeArtifactViewerComponentIdentity
    source_spatial_domain: SourceSpatialDomain

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))

    @property
    def identity_key(
        self,
    ) -> tuple[
        RuntimeArtifactViewerComponentIdentity,
        tuple[int, int] | None,
        tuple[int, int] | None,
    ]:
        domain = self.source_spatial_domain
        return self.components, domain.origin_yx, domain.source_shape_yx


@dataclass(frozen=True)
class RuntimeArtifactViewerExpectation:
    """One compiled artifact producer and its exact runtime viewer payloads."""

    producer_identity: StreamProducerIdentity
    payloads: tuple[RuntimeArtifactViewerPayloadExpectation, ...]

    def __post_init__(self) -> None:
        require_stream_producer_identity(
            self.producer_identity,
            "RuntimeArtifactViewerExpectation.producer_identity must be "
            "StreamProducerIdentity.",
        )
        payloads = tuple(self.payloads)
        identity_keys = tuple(payload.identity_key for payload in payloads)
        if len(identity_keys) != len(set(identity_keys)):
            raise ValueError(
                "Runtime artifact viewer payload identities must be unique per producer."
            )
        object.__setattr__(self, "payloads", payloads)


@dataclass(frozen=True)
class RuntimeArtifactAxisExpectation:
    """Artifact kinds owned by one compiled execution axis."""

    axis_id: str
    artifact_kinds: frozenset[type[ArtifactType]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis_id", str(self.axis_id))
        object.__setattr__(
            self,
            "artifact_kinds",
            frozenset(ArtifactType.coerce(kind) for kind in self.artifact_kinds),
        )


@dataclass(slots=True)
class RuntimeArtifactExecutionExpectation:
    """Runtime artifacts and file exports expected from one execution."""

    artifact_kinds: frozenset[type[ArtifactType]]
    exports: RuntimeExportExpectation
    axis_expectations: tuple[RuntimeArtifactAxisExpectation, ...]
    artifact_viewer: tuple[RuntimeArtifactViewerExpectation, ...] = ()

    @classmethod
    def from_executed_contexts(
        cls,
        executed_contexts: Mapping[str, ExecutingContext],
    ) -> RuntimeArtifactExecutionExpectation:
        """Derive execution expectations from compiler-owned output plans."""
        output_specs = tuple(
            dict.fromkeys(
                ArtifactSpec.output(
                    output.name,
                    output.artifact_type,
                    materialization=output.materialization,
                    viewer_streaming=output.viewer_streaming,
                    sidecar_role=output.sidecar_role,
                )
                for context in executed_contexts.values()
                for step_plan in context.step_plans.values()
                for output in step_plan.artifact_outputs.values()
            )
        )
        return cls(
            artifact_kinds=frozenset(spec.artifact_type for spec in output_specs),
            exports=RuntimeExportExpectation.from_output_specs(output_specs),
            artifact_viewer=runtime_artifact_viewer_expectations(executed_contexts),
            axis_expectations=tuple(
                RuntimeArtifactAxisExpectation(
                    axis_id=str(axis_id),
                    artifact_kinds=frozenset(
                        output.artifact_type
                        for plan in context.step_plans.values()
                        if plan.owns_runtime_outputs
                        for output in plan.artifact_outputs.values()
                    ),
                )
                for axis_id, context in executed_contexts.items()
            ),
        )

    def __post_init__(self) -> None:
        self.artifact_kinds = frozenset(
            ArtifactType.coerce(kind) for kind in self.artifact_kinds
        )
        self.axis_expectations = tuple(self.axis_expectations)
        if any(
            False
            for item in self.axis_expectations
        ):
            raise TypeError(
                "axis_expectations must contain RuntimeArtifactAxisExpectation values."
            )
        axis_ids = tuple(item.axis_id for item in self.axis_expectations)
        if len(axis_ids) != len(set(axis_ids)):
            raise ValueError("axis_expectations contain duplicate axis IDs.")
        owned_kinds = frozenset(
            kind for item in self.axis_expectations for kind in item.artifact_kinds
        )
        if owned_kinds != self.artifact_kinds:
            raise ValueError(
                "Compiled artifact kinds have no exact owning axis expectation."
            )
        self.artifact_viewer = tuple(self.artifact_viewer)
        producers = tuple(item.producer_identity for item in self.artifact_viewer)
        if len(producers) != len(set(producers)):
            raise ValueError(
                "Runtime artifact viewer expectations require one entry per producer."
            )


def runtime_artifact_viewer_expectations(
    executed_contexts: Mapping[str, ExecutingContext],
) -> tuple[RuntimeArtifactViewerExpectation, ...]:
    """Derive artifact-only viewer expectations from compiled plans and records."""

    expected_by_producer: dict[
        StreamProducerIdentity,
        list[RuntimeArtifactViewerPayloadExpectation],
    ] = {}
    for context in executed_contexts.values():
        for plan in context.step_plans.values():
            if not plan.streaming_configs or not plan.owns_runtime_outputs:
                continue

            for materialization in runtime_artifact_materializations_from_records(
                plan,
                context,
                context.runtime_value_store.observed_values,
            ):
                output_plan = materialization.output_plan
                if plan.compiled_function_pattern.publishes_output_to_main_flow(
                    output_plan,
                    materialization.record.key.scope.value_text,
                ):
                    continue
                viewer_outputs = materialization.viewer_outputs(plan, context)
                if not viewer_outputs:
                    continue
                producer = plan.producer_identity_for_artifact(output_plan)
                payloads = expected_by_producer.setdefault(producer, [])
                payloads.extend(
                    _runtime_artifact_viewer_output_payloads(
                        viewer_outputs,
                    )
                )

    return tuple(
        RuntimeArtifactViewerExpectation(
            producer_identity=producer,
            payloads=tuple(
                {payload.identity_key: payload for payload in payloads}.values()
            ),
        )
        for producer, payloads in expected_by_producer.items()
    )


def _runtime_artifact_viewer_output_payloads(
    outputs: tuple[Output, ...],
) -> tuple[RuntimeArtifactViewerPayloadExpectation, ...]:
    payloads: list[RuntimeArtifactViewerPayloadExpectation] = []
    for output in outputs:
        metadata = output.metadata
        if metadata is None:
            raise ValueError(
                f"Viewer materialization output {output.path!r} has no image metadata."
            )
        source_identity = metadata.source_provenance.scalar_source_identity
        if not source_identity.addressable:
            raise ValueError(
                f"Viewer materialization output {output.path!r} has no addressable "
                "source identity."
            )
        payloads.append(
            RuntimeArtifactViewerPayloadExpectation(
                components=tuple(
                    (component.name, str(value))
                    for component, value in source_component_metadata_items(
                        source_identity.component_metadata or {}
                    )
                ),
                source_spatial_domain=metadata.source_spatial_domain,
            )
        )
    return tuple(payloads)


@dataclass(frozen=True, kw_only=True)
class ObservedAxisRuntimeArtifactsFields:
    """Shared per-axis stored artifact records and file export observations."""

    __slots__ = ()

    records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]]
    exports: RuntimeExportObservation


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeArtifactExecutionObservation(ObservedAxisRuntimeArtifactsFields):
    """Observed runtime artifacts and file exports from one execution."""

    source_image_set_identity_policy: SourceImageSetIdentityPolicy = (
        SourceImageSetIdentityPolicy()
    )

    @classmethod
    def from_contexts(
        cls,
        execution_contexts: Mapping[str, ExecutingContext],
        *,
        runtime_observations: Sequence[RuntimeExecutionObservation],
    ) -> RuntimeArtifactExecutionObservation:
        identity_policies = frozenset(
            context.source_image_set_identity_policy
            for context in execution_contexts.values()
        )
        if len(identity_policies) > 1:
            raise ValueError(
                "Runtime artifact observation contexts disagree on source image-set "
                "identity policy."
            )
        return cls(
            records_by_axis=runtime_records_by_axis(execution_contexts),
            exports=RuntimeExportObservation.from_runtime_observations(
                runtime_observations
            ),
            source_image_set_identity_policy=next(
                iter(identity_policies),
                SourceImageSetIdentityPolicy(),
            ),
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "records_by_axis",
            MappingProxyType(
                {
                    str(axis): tuple(records)
                    for axis, records in self.records_by_axis.items()
                }
            ),
        )

    @property
    def record_counts_by_axis(self) -> Mapping[str, Mapping[type[ArtifactType], int]]:
        return MappingProxyType(
            {
                axis: MappingProxyType(
                    Counter(record.key.artifact_type for record in records)
                )
                for axis, records in self.records_by_axis.items()
            }
        )


def runtime_records_by_axis(
    execution_contexts: Mapping[str, ExecutingContext],
) -> Mapping[str, tuple[StoredRuntimeValue, ...]]:
    """Return stored runtime records from compiled execution contexts."""
    records_by_axis: dict[str, tuple[StoredRuntimeValue, ...]] = {}
    for axis_id, context in execution_contexts.items():
        store = context.runtime_value_store
        records_by_axis[str(axis_id)] = tuple(store.observed_values)
    return MappingProxyType(records_by_axis)


def runtime_output_roots(
    execution_contexts: Mapping[str, ProcessingContext],
    explicit_output_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return authoritative runtime output roots for compiled contexts."""
    roots: list[Path] = []
    for context in execution_contexts.values():
        if not context.step_plans:
            continue
        for plan in context.step_plans.values():
            roots.extend(plan.iter_runtime_output_roots())

    if roots:
        return tuple(dict.fromkeys(roots))
    if explicit_output_root is None:
        return ()
    return (Path(explicit_output_root),)


def runtime_artifact_execution_failures(
    expectation: RuntimeArtifactExecutionExpectation,
    observation: RuntimeArtifactExecutionObservation,
) -> tuple[str, ...]:
    """Return validation failures for runtime artifacts and file exports."""
    return (
        *_runtime_artifact_failures(expectation, observation),
        *runtime_export_failures(
            expectation.exports,
            observation.exports,
            observation.records_by_axis,
        ),
    )


def _runtime_artifact_failures(
    expectation: RuntimeArtifactExecutionExpectation,
    observation: RuntimeArtifactExecutionObservation,
) -> tuple[str, ...]:
    failures: list[str] = []
    record_counts = observation.record_counts_by_axis
    for item in expectation.axis_expectations:
        axis_id, kinds = item.axis_id, item.artifact_kinds
        counts = record_counts.get(axis_id, {})
        for kind in sorted(
            kinds,
            key=lambda artifact_kind: artifact_kind.value,
        ):
            if counts.get(kind, 0) == 0:
                failures.append(
                    f"axis {axis_id!r} produced no runtime records for "
                    f"declared artifact kind {kind.value!r}"
                )
    return tuple(failures)
