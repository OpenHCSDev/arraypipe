"""Generic artifact kind base family for ArrayPipe.

A kind validates, names, contextualizes, composes and materializes its payloads.
Domain specializations (for example imaging or model-training payloads)
subclass :class:`ArtifactType` and register themselves automatically via
:class:`AutoRegisterMeta`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from metaclass_registry import AutoRegisterMeta

from arraypipe.artifacts.payloads import AnyPayloadShape, NamedArtifactPayload, PayloadShape
from arraypipe.artifacts.plane_provenance import PlaneMetadata
from arraypipe.payload.runtime_plane_projection import (
    NO_PLANE_OUTPUT_PROJECTION,
    RuntimePlaneAxisProjector,
    RuntimePlaneAxisValueProjection,
    RuntimePlaneOutputProjection,
    RuntimeSlicePlaneAxis,
    RuntimeSliceProjectableValue,
    owned_runtime_value,
)
from arraypipe.payload.runtime_projection_source_identity import (
    preserve_declared_image_payload_axis,
)
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from arraypipe.pipeline.annotation_checks import annotation_accepts_runtime_type

_ArtifactOptionT = TypeVar("_ArtifactOptionT")


@dataclass(frozen=True, slots=True)
class CallableReturnSlotRequirement:
    """Required nominal return type for callable slots of one artifact kind."""

    required_type: type
    slot_label: str
    failure_reason: str


class ArtifactType(ABC, metaclass=AutoRegisterMeta):
    """Registered runtime artifact payload category."""

    __registry_key__ = "value"
    __skip_if_no_key__ = True

    value: ClassVar[str]
    payload_shape: ClassVar[type[PayloadShape]] = AnyPayloadShape
    participates_in_main_flow_output: ClassVar[bool] = False
    bears_measurements: ClassVar[bool] = False
    caches_measurement_table_query: ClassVar[bool] = False
    is_measurement_artifact: ClassVar[bool] = False
    is_relationship_artifact: ClassVar[bool] = False
    carries_source_image_context: ClassVar[bool] = False
    _runtime_value_type: ClassVar[type | None] = None
    callable_return_slot_requirement: ClassVar[CallableReturnSlotRequirement | None] = None

    @classmethod
    def validate_callable_return_slots(
        cls,
        func_name: str,
        slot_indices: tuple[int, ...],
        typed_variants: tuple[tuple[object, ...], ...],
        annotation_produces_runtime_type,
    ) -> None:
        """Validate typed callable return annotations for slots of this artifact kind."""
        requirement = cls.callable_return_slot_requirement
        if requirement is None or not slot_indices:
            return
        matching_variants = tuple(
            slots
            for slots in typed_variants
            if all(index < len(slots) for index in slot_indices)
        )
        if matching_variants and not any(
            all(
                annotation_produces_runtime_type(
                    slots[index], requirement.required_type
                )
                for index in slot_indices
            )
            for slots in matching_variants
        ):
            raise TypeError(
                f"callable {func_name!r} {requirement.slot_label} return slot(s) "
                f"{slot_indices!r} must explicitly return "
                f"{requirement.required_type.__name__}; {requirement.failure_reason}"
            )

    @classmethod
    def expected_table_schema_fields(cls, record: object) -> tuple[str, ...]:
        """Return declared measurement-table field names for export validation."""
        del record
        return ()

    @classmethod
    def preview_measurement_table(cls, record: object) -> object | None:
        """Return the stored table payload for live preview, if any."""
        del record
        return None

    @classmethod
    def attach_image_context_relations(
        cls, spec: _ArtifactOptionT, image_contexts: tuple[object, ...]
    ) -> _ArtifactOptionT:
        """Attach source-set context relations only to kinds that require them."""
        del image_contexts
        return spec

    @classmethod
    def declared_measurement_tables(
        cls,
        spec: object,
        adapter: object,
    ) -> tuple[object, ...]:
        """Load validated table inputs declared by ``spec``."""
        del spec, adapter
        return ()

    @classmethod
    def matches_object_measurement_source(
        cls,
        output: object,
        source: object,
    ) -> bool:
        """Whether ``output`` produces stored object measurements for ``source``."""
        del output, source
        return False

    @classmethod
    def measurement_source_names_for_alias(cls, alias: str) -> tuple[str, ...]:
        del alias
        return ()

    @staticmethod
    def unwrap_runtime_value(value: object) -> object:
        """Unwrap a RuntimeValue to its data; pass through raw payloads."""
        rt = ArtifactType._runtime_value_type
        return value.data if rt is not None and isinstance(value, rt) else value

    @classmethod
    def runtime_parameter_types(cls) -> tuple[type, ...]:
        """Return nominal payload types accepted by callable artifact parameters."""
        return ()

    @classmethod
    def accepts_parameter_annotation(cls, annotation: object) -> bool:
        """Return whether an annotation accepts this artifact's runtime payload."""
        return any(
            annotation_accepts_runtime_type(annotation, runtime_type)
            for runtime_type in cls.runtime_parameter_types()
        )

    @classmethod
    def accepts_declared_parameter_annotation(cls, annotation: object) -> bool:
        """Return whether a declared parameter annotation permits this artifact."""
        if annotation is inspect.Signature.empty or not cls.runtime_parameter_types():
            return True
        return cls.accepts_parameter_annotation(annotation)

    @classmethod
    def resolve_for_binding(cls) -> type[ArtifactType]:
        """Return the concrete artifact type used when bound as a declaration default."""
        return cls

    @classmethod
    def coerce(cls, artifact_type: ArtifactTypeValue) -> type[ArtifactType]:
        """Return the registered artifact type for a class or wire value."""
        if isinstance(artifact_type, str):
            try:
                return cls.__registry__[artifact_type]
            except KeyError as exc:
                raise ValueError(f"Unknown artifact type {artifact_type!r}.") from exc
        if isinstance(artifact_type, type) and issubclass(artifact_type, cls):
            return artifact_type.resolve_for_binding()
        raise TypeError(
            "Artifact type must be an ArtifactType class or registered value, "
            f"got {type(artifact_type).__name__}."
        )

    @classmethod
    def require_registered(
        cls,
        artifact_type: ArtifactTypeValue,
        field_name: str,
    ) -> type[ArtifactType]:
        """Return one registered kind for a declaration field, or fail."""
        resolved = cls.coerce(artifact_type)
        if resolved not in ArtifactType.__registry__.values():
            raise ValueError(
                f"{field_name} is not a registered ArtifactType: {resolved.__name__}."
            )
        return resolved

    @classmethod
    def description(cls) -> str:
        return f"{cls.payload_shape.name} {cls.value} payload"

    @classmethod
    def diagnostic_label(cls) -> str:
        """Return the stable artifact type label used in diagnostics."""
        return f"<{cls.__name__}: {cls.value!r}>"

    @classmethod
    def validate_output_declaration(cls, spec: Any) -> None:
        """Validate common kind invariants regardless of payload recording owner."""
        del spec

    @classmethod
    def validate_native_output_declaration(cls, spec: Any) -> None:
        """Validate kind requirements for native returned payloads."""
        del spec

    @classmethod
    def validate_recorded_output_declaration(
        cls,
        spec: Any,
        policy: Any,
    ) -> None:
        """Validate kind requirements for declaration-owned adapter recording."""
        del spec, policy

    @classmethod
    def normalize_group_scoped_payload(
        cls,
        output_plan: Any,
        value: object,
    ) -> object:
        """Normalize payload axes already represented by compiled group scope."""
        del output_plan
        return value

    @classmethod
    def uses_aggregate_materialization_identity(cls, data: object) -> bool:
        """Return whether one payload must be named as a semantic aggregate."""
        del data
        return False

    @classmethod
    def projected_materialization_base_path(
        cls,
        *,
        artifact_name: str,
        aggregate_filename: str,
        analysis_output_dir: str | Path,
        image_output_dir: str | Path,
    ) -> Path:
        """Return the writer-neutral base for projected source-plane outputs."""
        del artifact_name, image_output_dir
        return Path(analysis_output_dir) / aggregate_filename

    @classmethod
    def materialization_base_path(
        cls,
        *,
        descriptor_filename: str,
        source_identity_filename: str,
        analysis_output_dir: str | Path,
        image_output_dir: str | Path,
    ) -> Path:
        """Return the persistent base path for one scalar artifact output."""
        del source_identity_filename, image_output_dir
        return Path(analysis_output_dir) / descriptor_filename

    @classmethod
    def retained_filename_qualifier(cls, artifact_name: str) -> str | None:
        """Retain families whose existing paths already own artifact identity."""
        del artifact_name
        return None

    # -- contextualizing a returned value -------------------------------------

    @classmethod
    def owned_output(cls, output_value: object) -> object:
        """Return a function's returned value as this kind receives it."""
        return output_value

    @classmethod
    def contextualize_output(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        """Give one returned value the source context ``target`` declares."""
        return RuntimeSliceProjection.contextualized_output(
            cls,
            cls.owned_output(output_value),
            source_payload,
            target,
            plane_projection,
        )

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        """Contextualize one value that carries no image or slice alignment."""
        del source_payload, target, plane_projection
        return output_value

    @classmethod
    def contextualize_image(
        cls,
        source_payload: object,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        """Contextualize one returned array/image payload."""
        return cls.contextualize_value(
            source_payload, output_value, target, plane_projection
        )

    @classmethod
    def contextualize_projected_image(
        cls,
        source_payload: object,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        """Contextualize a result that declares its own source transformation."""
        return cls.contextualize_value(
            source_payload, output_value, target, plane_projection
        )

    @classmethod
    def contextualize_aligned(
        cls,
        source_payload: object,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        """Contextualize one returned value per runtime slice."""
        return cls.contextualize_value(
            source_payload, output_value, target, plane_projection
        )

    @classmethod
    def contextualize_output_from_projector(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projector: RuntimePlaneAxisProjector,
    ) -> object:
        """Keep context-free artifacts outside plane-axis projection."""
        del source_payload, target, plane_projector
        return output_value

    @classmethod
    def output_owns_source_context(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> bool:
        """Return whether a returned value already carries its source context."""
        del source_payload, output_value, target, plane_projection
        return False

    @classmethod
    def contextualize_projected_output(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projector: RuntimePlaneAxisProjector,
    ) -> object:
        """Resolve plane projection only after the artifact strategy is selected."""
        output_value = owned_runtime_value(output_value)
        plane_projection = preserve_declared_image_payload_axis(
            plane_projector,
            output_value,
            source_payload=source_payload,
        )
        if plane_projection is None and target.variable_components:
            plane_projection = RuntimePlaneAxisValueProjection.require_from_projector(
                plane_projector,
                RuntimeSlicePlaneAxis,
            )
        return cls.contextualize_output(
            source_payload,
            output_value,
            target,
            NO_PLANE_OUTPUT_PROJECTION
            if plane_projection is None
            else plane_projection,
        )

    # -- runtime payload validation and normalization -------------------------

    @classmethod
    def normalize_runtime_payload(
        cls,
        name: str,
        value: object,
    ) -> object:
        """Convert one raw return into this artifact type's nominal payload."""
        del name
        return value

    @classmethod
    def normalize_source_payload(
        cls,
        data: object,
        channel_axis: int,
    ) -> tuple[object, int | None]:
        """Normalize source payload according to this artifact's semantics."""
        return data, channel_axis

    @classmethod
    def source_image_payload_from_runtime_value(cls, value: object) -> object | None:
        """Read source payload context from this artifact's currently resolved payload."""
        del value
        return None

    @classmethod
    def compose_runtime_values(
        cls,
        values: Sequence[Any],
    ) -> object:
        """Compose producer records according to this artifact's semantics."""
        if len(values) != 1:
            raise ValueError(
                f"{cls.__name__} does not define grouped runtime composition for "
                f"{len(values)} values."
            )
        return values[0].data

    @classmethod
    def compose_runtime_groups(cls, values: Sequence[Any]) -> object:
        """Rebuild a producer's group axis from one record per group."""
        return cls.compose_runtime_values(values)

    @classmethod
    def normalize_slice_aligned_value(
        cls,
        value: Any,
        output_plan: Any,
        *,
        axis_id: str,
    ) -> object:
        """Keep one returned payload per runtime slice."""
        del output_plan, axis_id
        return value

    @classmethod
    def accepts_runtime_payload(cls, data: object) -> bool:
        """Return whether data satisfies this artifact's nominal payload contract."""
        return cls.payload_shape.accepts(data)

    @classmethod
    def validate_runtime_payload(
        cls,
        name: str,
        data: object,
    ) -> None:
        """Validate one nominal payload, or each payload it stores per slice."""
        members = RuntimeSliceProjection.stored_slices(data)
        invalid = tuple(
            type(member).__name__
            for member in members
            if not cls.accepts_runtime_payload(member)
        )
        if invalid:
            raise TypeError(
                f"Artifact {name!r} expected {cls.description()}, "
                f"got {', '.join(invalid)}."
            )
        if isinstance(data, NamedArtifactPayload):
            data.validate_artifact_name(name)

    @classmethod
    def materialization_payload(cls, value: Any) -> object:
        """Return the payload exposed to materializers for this artifact type."""
        return value.data

    @classmethod
    def materialization_image_metadata(cls, value: Any) -> PlaneMetadata:
        """Return the plane metadata this kind's payload carries for naming."""
        del value
        return RuntimeSliceProjectableValue.default_image_metadata()

    @classmethod
    def runtime_semantic_id(cls, data: object) -> str | None:
        """Return artifact-owned subidentity for one nominal runtime value."""
        del data
        return None

    @classmethod
    def reduce_materialization_records(
        cls,
        *,
        records: tuple[Any, ...],
        output_plan: Any,
    ) -> tuple[Any, ...]:
        """Reduce records across every compiled group of one artifact output."""
        del output_plan
        return records

    @classmethod
    def reduce_materialization_scopes(
        cls,
        *,
        records: tuple[Any, ...],
        output_plan: Any,
        group_key: str | None,
    ) -> tuple[Any, ...]:
        """Partition records by exact scope before artifact-specific reduction."""
        records_by_scope: dict[Any, list[Any]] = {}
        for record in records:
            records_by_scope.setdefault(record.key.scope, []).append(record)
        return tuple(
            reduced_record
            for scoped_records in records_by_scope.values()
            for reduced_record in cls.reduce_materialization_scope(
                records=tuple(scoped_records),
                output_plan=output_plan,
                group_key=group_key,
            )
        )

    @classmethod
    def reduce_materialization_scope(
        cls,
        *,
        records: tuple[Any, ...],
        output_plan: Any,
        group_key: str | None,
    ) -> tuple[Any, ...]:
        del output_plan, group_key
        if len(records) <= 1:
            return records
        record_locations = tuple(
            (
                record.key.semantic_id,
                record.location.path,
            )
            for record in records
        )
        raise RuntimeError(
            f"Ambiguous RuntimeValueStore records for planned artifact "
            f"materialization '{records[0].key.name}' "
            f"({records[0].key.artifact_type.value}) on axis "
            f"'{records[0].key.scope.axis_id}' group "
            f"{records[0].key.scope.value_text!r}: {record_locations!r}."
        )

    @classmethod
    def prior_measurement_lineage_spec(cls, spec: Any) -> Any:
        """Return ``spec`` when this kind participates in prior-measurement lineage, else None."""
        return spec

    @classmethod
    def database_export_input(
        cls,
        spec: Any,
        selected_image_names: frozenset[str],
        thumbnail_image_names: frozenset[str],
    ) -> Any:
        """Return the database export input spec for this artifact kind, or None."""
        del spec, selected_image_names, thumbnail_image_names
        return None

    @classmethod
    def handle_artifact_contract_outputs(cls, sidecar: Any, declared: Any) -> None:
        """Dispatch behavior for artifact_contract_outputs."""
        del sidecar, declared

    @classmethod
    def attach_output_relations(cls, output: Any, relations: Any) -> Any:
        """Dispatch behavior for artifact_contract_outputs."""
        del relations
        return output

    handle_bind_parameters: ClassVar[bool] = True

    @classmethod
    def handle_declared_measurement_input_records(
        cls, records: Any, match_group: bool, owner: Any, storage_plan: Any
    ) -> None:
        """Dispatch behavior for declared_measurement_input_records."""
        del records, match_group, owner, storage_plan

    handle_finalize_artifact_contract_outputs: ClassVar[bool] = False

    @classmethod
    def handle_is_image_payload(cls) -> bool:
        """Dispatch behavior for is_image_payload."""
        return False

    @classmethod
    def primary_plane_types(cls) -> tuple[type[ArtifactType], ...]:
        """The registered primary-plane artifact types: one for an image domain, none otherwise."""
        return tuple(
            member for member in cls.__registry__.values() if member.handle_is_image_payload()
        )

    @classmethod
    def default_primary_plane_type(cls) -> type[ArtifactType]:
        """Return the registered primary-plane artifact type for the active domain."""
        for member in cls.primary_plane_types():
            return member
        raise LookupError("No primary-plane ArtifactType is registered.")

    @classmethod
    def handle_record_measurement_tables(
        cls, artifact_batch: Any, spec: Any, dialect: Any
    ):
        """Dispatch behavior for _record_measurement_tables."""
        del artifact_batch, spec, dialect
        yield from ()

    @classmethod
    def handle_relationship_distance_measurements_apply(cls, declarations: Any) -> bool:
        """Dispatch behavior for relationship_distance_measurements_apply."""
        del declarations
        return False

    @classmethod
    def handle_runtime_value(
        cls, spec: Any, edge: Any, owner: Any, for_parameter: bool, runtime_callable_argument: Any
    ) -> Any:
        """Dispatch behavior for runtime_value."""
        del spec, for_parameter, runtime_callable_argument
        return owner.artifact_value(edge)

    @classmethod
    def validate_scalar_parameter_bindings(
        cls,
        function_name: str,
        parameter_name: str,
        bound_refs: tuple[object, ...],
    ) -> None:
        """Reject multiple exact artifact occurrences for scalar artifact-fed parameters."""
        raise ValueError(
            f"Callable {function_name!r} scalar artifact-fed parameter "
            f"{parameter_name!r} has multiple exact artifact occurrences "
            f"{bound_refs!r}."
        )

    @classmethod
    def project_crop_topology_inputs(
        cls,
        input_specs: Any,
        topology_input: Any,
        primary_image: Any,
        broadcast_relation_cls: Any,
    ) -> Any:
        """Project crop topology broadcast relations when the topology requires it."""
        del topology_input, primary_image, broadcast_relation_cls
        return input_specs

    @classmethod
    def answer_is_relationship_artifact[T](cls, ref: T) -> tuple[T, ...]:
        """Answer is_relationship_artifact branch on arraypipe.artifacts.kinds.ArtifactType."""
        return ()

    @classmethod
    def check_artifact_kind(cls) -> None:
        raise ValueError(f'NamedSourceBinding primary-plane projections require an image artifact kind, got {cls.__name__}.')

    @classmethod
    def for_is_measurement_artifact_measurement_refs[T](cls, ref: T) -> tuple[T, ...]:
        """Answer is_measurement_artifact branch for DebugArtifactRefProjection.measurement_refs."""
        return ()

    @classmethod
    def for_is_measurement_artifact_post_init(cls, owner) -> None:
        """Answer is_measurement_artifact branch for ArtifactSpec.__post_init__."""
        raise TypeError('ArtifactSpec.measurement_feature_owner requires a MeasurementFeatureOwner type on a measurements artifact.')


ArtifactTypeValue = type[ArtifactType] | str


def artifact_type_strategy_key_from_class(name: str, cls: type[object]) -> str | None:
    """Return the nominal strategy key for a class declaring an ArtifactType member."""
    del name
    member = cls.__dict__.get("artifact_type")
    if isinstance(member, type) and issubclass(member, ArtifactType):
        return artifact_type_strategy_key(member)
    return None


def artifact_type_strategy_key(artifact_type: type[ArtifactType]) -> str:
    """Return the JSON-safe nominal key for an artifact-type strategy."""
    return f"{artifact_type.__module__}.{artifact_type.__qualname__}"


class ArtifactTypeStrategyMatchMixin:
    """MRO match hook for strategy roots selected by ArtifactType inheritance."""

    artifact_type: ClassVar[type[ArtifactType] | None] = None
    __key_extractor__ = staticmethod(artifact_type_strategy_key_from_class)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        key = artifact_type_strategy_key_from_class(cls.__name__, cls)
        if key is not None and cls.__dict__.get("strategy_key") is None:
            cls.strategy_key = key

    def matches(self, context: type[ArtifactType]) -> bool:
        artifact_type = type(self).artifact_type
        return artifact_type is not None and issubclass(
            ArtifactType.coerce(context), artifact_type
        )


class NominalPayloadKind(ArtifactType):
    """Capability of a kind whose payloads are instances of one nominal type."""

    @classmethod
    @abstractmethod
    def runtime_payload_type(cls) -> type:
        """Return the nominal type every payload of this kind is an instance of."""

    @classmethod
    def accepts_runtime_payload(cls, data: object) -> bool:
        return isinstance(data, cls.runtime_payload_type())


class SourceContextKind:
    """Capability of a kind whose payloads receive the source payload's context."""

    carries_source_image_context: ClassVar[bool] = True

    @classmethod
    def contextualize_output_from_projector(
        cls,
        source_payload: object,
        output_value: object,
        target: Any,
        plane_projector: RuntimePlaneAxisProjector,
    ) -> object:
        return cls.contextualize_projected_output(
            source_payload,
            output_value,
            target,
            plane_projector,
        )


class SpecialArtifactType(ArtifactType):
    """Generic artifact type for explicit side-channel payloads."""

    value = "special"


class DefaultPrimaryPlaneArtifactType(ArtifactType):
    """Sentinel selecting the active domain's registered primary-plane ArtifactType."""

    @classmethod
    def resolve_for_binding(cls) -> type[ArtifactType]:
        return ArtifactType.default_primary_plane_type()


@dataclass(frozen=True)
class NamedTypedArtifact:
    """Shared artifact name and nominal ArtifactType class."""

    name: str
    artifact_type: type[ArtifactType]
