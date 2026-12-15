"""The artifact kind family: what each kind of artifact payload means.

A kind validates, names, contextualizes, composes and materializes its payloads.
It never switches on a payload's type: each payload answers through its own
methods (``contextualized_output``, ``stored_slices``, ``match_alignment``), and
a kind with one nominal payload type declares it once.
"""
from __future__ import annotations

from dataclasses import replace


from arraypipe.artifacts.specs import MeasurementFeatureOwner
from arraypipe.measurements.measurement_rows_axis_projections import measurement_rows_with_source_provenance
from arraypipe.measurements.measurement_table_joins import (
    join_measurement_tables,
    join_measurement_tables_artifact,
    shared_measurement_row_axis_domain,
)
from arraypipe.measurements.qualified_measurement_rows import MeasurementRowOwnership
from arraypipe.measurements.runtime_measurements import (
    MeasurementRowAxisField,
    MeasurementTable,
)
from arraypipe.measurements.runtime_spatial_graph import SpatialGraph
from arraypipe.measurements.runtime_spatial_grid import SpatialGrid
from arraypipe.object_labels.object_label_storage import normalize_source_label_data
from arraypipe.object_labels.object_label_variants import ObjectLabelSet
from arraypipe.object_labels.runtime_object_label_aggregation import ObjectLabelPure2DSliceAggregator
from arraypipe.object_labels.runtime_object_label_building import SourceImageObjectLabelBuildRequest
from arraypipe.object_labels.runtime_object_labels import ObjectLabelValue
from arraypipe.object_labels.runtime_relationship_values import ObjectRelationship
from arraypipe.payload.runtime_plane_projection import RuntimeSlicePlaneAxis
from polystore.constants import Backend

from abc import abstractmethod
from collections.abc import Sequence
from typing import cast


from arraypipe.payload.runtime_tabular_values import TablePayloadShape
from arraypipe.artifacts.payloads import MappingPayloadShape
from arraypipe.axes.axis_declarations import AxisFamily
from arraybridge import detect_memory_type
from arraypipe.payload.runtime_plane_projection import (
    RuntimePlaneAxisProjector,
    RuntimePlaneAxisValueProjection,
    RuntimePlaneOutputProjection,
)
from arraypipe.payload.runtime_slice_alignment import RuntimeSliceAlignedValues
from arraypipe.payload.runtime_tabular_values import ColumnarRows
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from arraypipe.payload.runtime_plane_projection import as_runtime_value
from arraypipe.dataset_sources.source_plane_alignment import SourcePlaneIdentitySequenceAlignment
from arraypipe.payload.image_payload_artifact_ops import (
    ImageArtifactRuntimeMixin,
    ImagePayloadArtifactKind,
)
from arraypipe.artifacts.kinds import (
    ArtifactType,
    CallableReturnSlotRequirement,
    NominalPayloadKind,
    SourceContextKind,
    _ArtifactOptionT,
)


class ImageArtifactType(ImageArtifactRuntimeMixin):
    """Image array artifact type."""

    value = "image"

    @classmethod
    def project_crop_topology_inputs(
        cls,
        input_specs,
        topology_input,
        primary_image,
        broadcast_relation_cls,
    ):
        projected_topology = topology_input.with_group_scope_relation(
            broadcast_relation_cls(source=primary_image.ref())
        )
        return tuple(
            projected_topology if spec.ref() == topology_input.ref() else spec
            for spec in input_specs
        )

    @classmethod
    def database_export_input(
        cls,
        spec,
        selected_image_names: frozenset[str],
        thumbnail_image_names: frozenset[str],
    ):
        if spec.name not in selected_image_names:
            return None
        return spec.as_database_image_input(
            is_thumbnail=spec.name in thumbnail_image_names,
        )

    @classmethod
    def handle_artifact_contract_outputs(cls, sidecar, declared) -> None:
        declared.append(sidecar)

    handle_bind_parameters = False
    @classmethod
    def validate_scalar_parameter_bindings(
        cls,
        function_name: str,
        parameter_name: str,
        bound_refs: tuple[object, ...],
    ) -> None:
        del function_name, parameter_name, bound_refs

    @classmethod
    def handle_runtime_value(cls, spec, edge, owner, for_parameter: bool, RuntimeCallableArgument):
        del for_parameter
        value = owner.normalized_image_runtime_input_value(spec, owner.artifact_value(edge))
        if not spec.stack_broadcast_sources():
            return value
        broadcast_source_ref, = spec.stack_broadcast_sources()
        broadcast_source = owner.stack_broadcast_source_value(broadcast_source_ref)
        slice_count = RuntimeSliceProjection.slice_count_from_values((value,))
        if slice_count is None:
            return value
        runtime_projection = RuntimePlaneAxisValueProjection.from_projector(
            owner.adapter, RuntimeSlicePlaneAxis, ()
        )
        if runtime_projection is not None and runtime_projection.axis_size == slice_count:
            projected = runtime_projection.project_slice_if_selected(
                value, RuntimeSliceProjection
            )
            if projected is not None:
                return cast(RuntimeCallableArgument, projected)
        source_slice_count = RuntimeSliceProjection.slice_count_from_values((broadcast_source,))
        if source_slice_count == slice_count:
            return value
        if source_slice_count is None and slice_count == 1:
            return cast(RuntimeCallableArgument, RuntimeSliceProjection.value_for_singleton_slice(value, source_description=f'{owner.module_name} stack-broadcast input {spec.ref()!r}'))
        identity_policy = owner.adapter.request.source_binding_plan.image_set_identity_policy()
        image_axis = broadcast_source.metadata.source_provenance.image_set_axis(identity_policy)
        value_axis = value.metadata.source_provenance.image_set_axis(identity_policy)
        selected_indices = SourcePlaneIdentitySequenceAlignment(image_axis, value_axis).target_indexes_for_image_planes()
        if selected_indices is None or len(selected_indices) != 1:
            raise ValueError(f'{owner.module_name} stack-broadcast input {spec.ref()!r} cannot align to its declared source {broadcast_source_ref!r}.')
        return cast(RuntimeCallableArgument, RuntimeSliceProjection.value_for_slice(value, RuntimePlaneAxisValueProjection.from_selected_plane(axis=RuntimeSlicePlaneAxis, plane_index=selected_indices[0], axis_size=slice_count)))


class RuntimeParameterTypesArtifactType(ArtifactType):
    """Shared runtime_parameter_types override beneath ArtifactType."""

    @classmethod
    def runtime_parameter_types(cls) -> tuple[type, ...]:
        return (cls.runtime_payload_type(),)


class SingleOrGroupedRuntimeValueArtifactType(ArtifactType):
    """Artifact type returning single values directly and delegating multi-value groups."""

    @classmethod
    def compose_runtime_values(
        cls,
        values: Sequence[RuntimeValue],
    ) -> object:
        """Compose single runtime values directly or delegate to grouped composition."""
        if len(values) == 1:
            return values[0].data
        return cls.compose_runtime_groups(values)


class ObjectLabelsArtifactType(
    RuntimeParameterTypesArtifactType,
    NominalPayloadKind,
    ImagePayloadArtifactKind,
    SingleOrGroupedRuntimeValueArtifactType,
):
    """Object-label array artifact type."""

    value = "object_labels"
    payload_shape = ObjectLabelValue.payload_shape
    callable_return_slot_requirement = CallableReturnSlotRequirement(
        required_type=ObjectLabelValue,
        slot_label="object-label",
        failure_reason=(
            "raw arrays do not declare object identity or plane semantics."
        ),
    )

    @classmethod
    def description(cls) -> str:
        return "object_labels payload"

    @classmethod
    def runtime_payload_type(cls) -> type:

        return ObjectLabelValue

    @classmethod
    def attach_image_context_relations(
        cls, spec: _ArtifactOptionT, image_contexts: tuple[object, ...]
    ) -> _ArtifactOptionT:
        if not image_contexts:
            return spec
        return replace(spec, relations=(*spec.relations, *image_contexts))

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: object,
        target: OutputTarget,
        plane_projection: RuntimePlaneAxisValueProjection | None,
    ) -> object:
        raise TypeError(
            f"Object-label output {type(output_value).__name__} has no "
            "registered nominal strategy; return an ObjectLabelValue or an "
            "image payload."
        )

    @classmethod
    def contextualize_image(
        cls,
        source_payload: object,
        output_value: ImagePayload,
        target: OutputTarget,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        return output_value.object_label_output(
            source_payload,
            plane_projection.as_optional_axis_projection(),
            build_request_cls=SourceImageObjectLabelBuildRequest,
        )

    @classmethod
    def contextualize_aligned(
        cls,
        source_payload: object,
        output_value: RuntimeSliceAlignedValueSet,
        target: OutputTarget,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        return output_value.object_label_output(
            source_payload,
            plane_projection.as_optional_axis_projection(),
            build_request_cls=SourceImageObjectLabelBuildRequest,
        )

    @classmethod
    def _bind_compiled_name(cls, name: str, value: object) -> object:
        """Bind or validate the compiled identity of one nominal label value."""


        if cls.accepts_runtime_payload(value):
            return ObjectLabelSet.named(name, value)
        return value

    @classmethod
    def normalize_runtime_payload(
        cls,
        name: str,
        value: object,
    ) -> object:
        """Bind scalar object labels to their compiled artifact identity."""


        return RuntimeSliceProjection.bind_compiled_object_label_name(
            value, cls, name
        )

    @classmethod
    def normalize_source_payload(
        cls,
        data: object,
        channel_axis: int,
    ) -> tuple[object, int | None]:
        """Convert color-coded source labels into integer label IDs."""

        return normalize_source_label_data(data, channel_axis), None

    @classmethod
    def _aggregated(cls, name: str, labels: tuple[object, ...]) -> object:

        aggregated = ObjectLabelPure2DSliceAggregator.aggregate(
            labels,
            detect_memory_type(labels[0].labels),
            plane_axis=RuntimeSlicePlaneAxis,
        )
        return cls._bind_compiled_name(name, aggregated)

    @classmethod
    def compose_runtime_groups(cls, values: Sequence[RuntimeValue]) -> object:
        """Aggregate grouped object-label records into one runtime stack."""

        labels = tuple(value.data for value in values)
        if len({value.representation for value in labels}) != 1:
            raise ValueError(
                "Cannot compose grouped object labels with mixed representations."
            )
        return cls._aggregated(values[0].key.name, labels)

    @classmethod
    def normalize_slice_aligned_value(
        cls,
        value: RuntimeSliceAlignedValueSet[object],
        output_plan: ArtifactOutputPlan,
        *,
        axis_id: str,
    ) -> object:
        """Aggregate object-label slices into one plane-scoped label domain."""

        slices = value.values
        if all(cls.accepts_runtime_payload(item) for item in slices):
            return cls._aggregated(output_plan.name, slices)
        return super().normalize_slice_aligned_value(
            value, output_plan, axis_id=axis_id
        )

    @classmethod
    def attach_output_relations(cls, output, relations):
        return replace(output, relations=(*output.relations, *relations))

    handle_finalize_artifact_contract_outputs = True

    @classmethod
    def handle_runtime_value(cls, spec, edge, owner, for_parameter: bool, RuntimeCallableArgument):
        del RuntimeCallableArgument
        payload = owner.object_label_set_for_value(spec, owner.artifact_value(edge))
        return owner.project_label_argument(payload) if for_parameter else payload


class DatabaseExportableInputArtifactKind:
    """Artifact kinds unconditionally exported as ExportToDatabase inputs."""

    @classmethod
    def database_export_input(
        cls,
        spec,
        selected_image_names: frozenset[str],
        thumbnail_image_names: frozenset[str],
    ):
        del selected_image_names, thumbnail_image_names
        return spec.as_input()


class MeasurementBearingArtifactType(DatabaseExportableInputArtifactKind, ArtifactType):
    """Artifact whose current payload exposes native measurement tables."""

    bears_measurements = True

    @classmethod
    @abstractmethod
    def measurement_tables(
        cls, value: RuntimeValue, dialect: MeasurementDialect
    ) -> tuple[MeasurementTable, ...]:
        """Derive table views without publishing a second artifact record."""

    @classmethod
    def handle_record_measurement_tables(
        cls, artifact_batch, spec, dialect: MeasurementDialect
    ):
        record_tables = tuple(
            (record, table)
            for axis_records in artifact_batch.records(spec.ref()).values()
            for record in axis_records
            for table in cls.measurement_tables(record, dialect)
        )
        shared_measurement_row_axis_domain(spec.name, tuple((table for _record, table in record_tables)), MeasurementRowAxisField.SLICE_INDEX)
        yield (spec, record_tables)


class MeasurementsArtifactType(NominalPayloadKind, MeasurementBearingArtifactType):
    """Measurement-table artifact type."""

    value = "measurements"
    is_measurement_artifact = True
    payload_shape = TablePayloadShape
    caches_measurement_table_query = True
    callable_return_slot_requirement = CallableReturnSlotRequirement(
        required_type=ColumnarRows,
        slot_label="measurement",
        failure_reason=(
            "raw records and sequences erase the declared measurement schema."
        ),
    )

    @classmethod
    def handle_runtime_value(cls, spec, edge, owner, for_parameter: bool, RuntimeCallableArgument):
        del for_parameter, RuntimeCallableArgument
        return owner.measurement_rows_runtime_input_value(spec, owner.artifact_value(edge))

    @classmethod
    def expected_table_schema_fields(cls, record: object) -> tuple[str, ...]:
        return tuple(field.name for field in cast(MeasurementTable, record.data).rows.fields)

    @classmethod
    def preview_measurement_table(cls, record: object) -> MeasurementTable:
        return cast(MeasurementTable, record.data)

    @classmethod
    def declared_measurement_tables(
        cls,
        spec: object,
        adapter: object,
    ) -> tuple[MeasurementTable, ...]:
        tables: list[MeasurementTable] = []
        for record in adapter.artifact_input_records(spec.name, cls):
            table = record.data
            if not cls.accepts_runtime_payload(table):
                raise TypeError(
                    f"Declared measurement input {spec.name!r} carries "
                    f"{type(table).__name__}, not MeasurementTable."
                )
            tables.append(cast(MeasurementTable, table))
        return tuple(tables)

    @classmethod
    def matches_object_measurement_source(
        cls,
        output: object,
        source: object,
    ) -> bool:
        return output.plan_type.is_output_plan and any(
            relation.source == source for relation in output.relations
        )

    @classmethod
    def runtime_payload_type(cls) -> type:

        return MeasurementTable

    @classmethod
    def measurement_tables(
        cls, value: RuntimeValue, dialect: MeasurementDialect
    ) -> tuple[MeasurementTable, ...]:
        del dialect
        return (cast(MeasurementTable, value.data),)

    @staticmethod
    def _validate_table(
        output_value: MeasurementTable,
        target: OutputTarget,
        subject: MeasurementSubject,
    ) -> None:
        target.validate_payload_name(output_value)
        if output_value.subject != subject:
            raise ValueError(
                f"Measurement output {target.describe()} declares subject "
                f"{subject!r}, but returned {output_value.subject!r}."
            )

    @staticmethod
    def _contextualized_rows(
        rows: ColumnarRows,
        *,
        subject: MeasurementSubject,
        source_provenance: SourceImageProvenance,
    ) -> ColumnarRows:

        owned_rows = MeasurementRowOwnership(
            object_name=subject.object_name,
            source_image_name=subject.source_image_name,
        ).annotate_rows(rows)
        if not TablePayloadShape.accepts(owned_rows):
            raise TypeError(
                "Measurement row ownership must preserve the nominal ColumnarRows "
                f"carrier, got {type(owned_rows).__name__}."
            )
        return measurement_rows_with_source_provenance(
            owned_rows,
            source_provenance,
        )

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: object,
        target: OutputTarget,
        plane_projection: RuntimePlaneAxisValueProjection | None,
    ) -> object:
        """Own returned rows as this output's table, in the source's context."""


        del plane_projection
        subject = target.require_measurement_subject()
        source_provenance = as_runtime_value(source_payload).image_metadata.source_provenance
        if cls.accepts_runtime_payload(output_value):
            cls._validate_table(output_value, target, subject)
            contextualized_provenance = (
                output_value.source_provenance.with_missing_from(source_provenance)
            )
            return output_value.replace_fields(
                rows=cls._contextualized_rows(
                    output_value.rows,
                    subject=subject,
                    source_provenance=contextualized_provenance,
                ),
                source_provenance=contextualized_provenance,
            )
        if not cls.payload_shape.accepts(output_value):
            raise TypeError(
                f"Measurement output {target.describe()} requires ColumnarRows "
                f"or MeasurementTable, got {type(output_value).__name__}."
            )
        return MeasurementTable(
            name=target.name,
            rows=cls._contextualized_rows(
                output_value,
                subject=subject,
                source_provenance=source_provenance,
            ),
            source_image_name=subject.source_image_name,
            subject=subject,
            source_provenance=source_provenance,
        )

    @classmethod
    def contextualize_output_from_projector(
        cls,
        source_payload: object,
        output_value: object,
        target: OutputTarget,
        plane_projector: RuntimePlaneAxisProjector,
    ) -> object:
        """Validate nominal identity before generic plane projection inspects it."""

        subject = target.require_measurement_subject()
        if cls.accepts_runtime_payload(output_value):
            cls._validate_table(output_value, target, subject)
        return cls.contextualize_projected_output(
            source_payload,
            output_value,
            target,
            plane_projector,
        )

    @classmethod
    def validate_output_declaration(cls, spec: ArtifactSpec) -> None:
        """Reject incompatible row domains before payload-owner validation.

        The payload owner determines whether distinct named subjects can occupy
        the output. Native and ordinary recorded tables require one exact
        subject; row-owning recorders preserve each subject's identity.
        """

        subjects = spec.measurement_subjects()
        if len({(subject.scope, subject.id_field) for subject in subjects}) > 1:
            spec.measurement_subject()

    @classmethod
    def validate_native_output_declaration(cls, spec: ArtifactSpec) -> None:
        spec.require_measurement_subject()

    @classmethod
    def validate_recorded_output_declaration(
        cls,
        spec: ArtifactSpec,
        policy: type[AdapterRecordedArtifactOutputPolicy],
    ) -> None:
        policy.validate_measurement_subject(spec)

    @classmethod
    def runtime_parameter_types(cls) -> tuple[type, ...]:

        return (ColumnarRows,)

    @classmethod
    def runtime_semantic_id(cls, data: object) -> str | None:
        if cls.accepts_runtime_payload(data):
            return data.runtime_semantic_id
        return None

    @classmethod
    def compose_runtime_values(
        cls,
        values: Sequence[RuntimeValue],
    ) -> object:
        """Concatenate exact producer-group measurement tables."""


        return join_measurement_tables(
            values[0].key.name, tuple(value.data for value in values)
        )

    @classmethod
    def materialization_payload(cls, value: RuntimeValue) -> object:
        if not cls.accepts_runtime_payload(value.data):
            cls.validate_runtime_payload(value.name, value.data)
        return value.data

    @classmethod
    def uses_aggregate_materialization_identity(cls, data: object) -> bool:
        """Name multi-plane measurement tables by artifact, not a sample plane."""

        if cls.accepts_runtime_payload(data):
            provenance = data.source_provenance
            return bool(
                provenance.varying_plane_component_values(AxisFamily.active().axes)
                or len(provenance.represented_source_identities) > 1
            )
        return False

    @classmethod
    def reduce_materialization_scope(
        cls,
        *,
        records: tuple[StoredRuntimeValue, ...],
        output_plan: ArtifactOutputPlan,
        group_key: str | None,
    ) -> tuple[StoredRuntimeValue, ...]:

        RuntimeValue = ArtifactType._runtime_value_type

        if len(records) <= 1:
            return records
        group_plan = output_plan.for_group(group_key)
        tables = tuple(cast(MeasurementTable, record.data) for record in records)
        table = join_measurement_tables_artifact(output_plan.name, tables)
        value = RuntimeValue.normalize_for_execution_scope(
            group_plan,
            table,
            execution_scope=records[0].key.scope,
        )
        return (
            records[0].with_grouped_value(
                value,
                path=group_plan.path,
                backend=Backend.MEMORY.value,
            ),
        )

    @classmethod
    def prior_measurement_lineage_spec(cls, spec):
        del spec
        return None

    @classmethod
    def handle_declared_measurement_input_records(cls, records, match_group: bool, owner, storage_plan) -> None:
        records.extend(owner.artifact_input_records(storage_plan.name, MeasurementsArtifactType) if match_group else owner._artifact_input(storage_plan.name, MeasurementsArtifactType).all_records(owner.request.context.runtime_value_store))

    @classmethod
    def for_is_measurement_artifact_measurement_refs[T](cls, ref: T) -> tuple[T, ...]:
        return (ref,)

    @classmethod
    def for_is_measurement_artifact_post_init(cls, owner) -> None:
        if not issubclass(owner.measurement_feature_owner, MeasurementFeatureOwner):
            raise TypeError('ArtifactSpec.measurement_feature_owner requires a MeasurementFeatureOwner type on a measurements artifact.')


class ObjectLineageArtifactType(
    NominalPayloadKind,
    SingleOrGroupedRuntimeValueArtifactType,
):
    """Internal directed object lineage used to project object measurements."""

    value = "object_lineage"
    payload_shape = TablePayloadShape

    @classmethod
    def runtime_payload_type(cls) -> type:
        return ObjectRelationship

    @classmethod
    def compose_runtime_groups(cls, values: Sequence[RuntimeValue]) -> object:
        """Keep each producer group as one slice of an aligned value."""

        return RuntimeSliceAlignedValues(tuple(value.data for value in values))


class RelationshipsArtifactType(DatabaseExportableInputArtifactKind, ObjectLineageArtifactType):
    """Explicitly recorded directed relationship exported to external consumers."""

    value = "relationships"
    is_relationship_artifact = True

    @classmethod
    def materialization_payload(cls, value: RuntimeValue) -> object:
        return value.data.as_table()

    @classmethod
    def handle_relationship_distance_measurements_apply(cls, declarations):
        return declarations[0].projects_parent_child_measurements()

    @classmethod
    def answer_is_relationship_artifact[T](cls, ref: T) -> tuple[T, ...]:
        return (ref,)


class TableArtifactType(ArtifactType):
    """Generic table artifact type."""

    value = "table"
    payload_shape = TablePayloadShape


class SpatialGridArtifactType(
    RuntimeParameterTypesArtifactType,
    NominalPayloadKind,
    SourceContextKind,
    MeasurementBearingArtifactType,
):
    """Spatial-grid mapping artifact type."""

    value = "spatial_grid"
    payload_shape = MappingPayloadShape

    @classmethod
    def description(cls) -> str:
        return "spatial grid mapping"

    @classmethod
    def runtime_payload_type(cls) -> type:

        return SpatialGrid

    @classmethod
    def measurement_tables(
        cls, value: RuntimeValue, dialect: MeasurementDialect
    ) -> tuple[MeasurementTable, ...]:

        return value.data.spatial_grid_measurement_tables(dialect)

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: SpatialGrid,
        target: OutputTarget,
        plane_projection: RuntimePlaneAxisValueProjection | None,
    ) -> object:
        del target, plane_projection
        return output_value.replace_fields(
            source_provenance=output_value.source_provenance.with_missing_from(
                source_payload.metadata.source_provenance
            )
        )

    @classmethod
    def contextualize_aligned(
        cls,
        source_payload: object,
        output_value: RuntimeSliceAlignedValueSet,
        target: OutputTarget,
        plane_projection: RuntimePlaneAxisValueProjection | None,
    ) -> object:
        RuntimePlaneAxisValueProjection.require_axis_size(
            plane_projection,
            output_value.slice_count,
            value_name="Runtime-slice-aligned spatial grids",
        )
        return output_value.map_indexed_slices(
            lambda slice_index, grid: cls.contextualize_value(
                source_payload, grid, target, None
            ).replace_fields(slice_index=slice_index)
        )

    @classmethod
    def normalize_runtime_payload(
        cls,
        name: str,
        value: object,
    ) -> object:
        """Normalize scalar or runtime-slice grid returns to nominal values."""


        def grid(item: object) -> SpatialGrid:
            return SpatialGrid.from_runtime_value(name, item)

        if isinstance(value, (list, tuple)):
            value = RuntimeSliceAlignedValues(tuple(value))
        return RuntimeSliceProjection.map_slices(value, grid)

    @classmethod
    def compose_runtime_values(
        cls,
        values: Sequence[RuntimeValue],
    ) -> object:
        """Compose only spatial grids with identical declared slice domains."""


        grids = tuple(value.data for value in values)

        first_layout = grids[0].spatial_grid_composition_layout()
        conflicting = tuple(
            index
            for index, grid in enumerate(grids)
            if grid.spatial_grid_composition_layout() != first_layout
        )
        if conflicting:
            raise ValueError(
                "Grouped spatial-grid composition requires identical grids and "
                f"identical runtime-slice alignment; values {conflicting!r} differ "
                "from the first."
            )
        return grids[0]

    @classmethod
    def materialization_payload(cls, value: RuntimeValue) -> object:
        return value.data.spatial_grid_materialization_payload()


class SpatialGraphArtifactType(
    NominalPayloadKind,
    SourceContextKind,
    RuntimeParameterTypesArtifactType,
):
    """Spatial graph with edge paths, topology, and scalar edge features."""

    value = "spatial_graph"

    @classmethod
    def description(cls) -> str:
        return "spatial graph payload"

    @classmethod
    def runtime_payload_type(cls) -> type:

        return SpatialGraph

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: object,
        target: OutputTarget,
        plane_projection: RuntimePlaneAxisValueProjection | None,
    ) -> object:
        del plane_projection
        if not cls.accepts_runtime_payload(output_value):
            raise TypeError(
                "Spatial graph output requires SpatialGraph, got "
                f"{type(output_value).__name__}."
            )
        target.validate_payload_name(output_value)
        return output_value.contextualized_source_metadata(source_payload.metadata)


class MetadataArtifactType(ArtifactType):
    """Metadata mapping artifact type."""

    value = "metadata"
    payload_shape = MappingPayloadShape

    @classmethod
    def description(cls) -> str:
        return "metadata mapping"
