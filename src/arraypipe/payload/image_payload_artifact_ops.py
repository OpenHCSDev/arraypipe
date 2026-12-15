"""Image artifact runtime contextualization, composition, and materialization ops."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from arraypipe.artifacts.kinds import ArtifactType, SourceContextKind
from arraypipe.payload.runtime_array_values import ArrayPayloadShape
from arraypipe.payload.runtime_array_values import RuntimeArrayPayload
from arraypipe.payload.runtime_image_values import (
    stack_image_payloads,
)
from arraypipe.payload.runtime_plane_projection import (
    NO_PLANE_OUTPUT_PROJECTION,
    RuntimePlaneAxisValueProjection,
    RuntimePlaneOutputProjection,
    RuntimeSlicePlaneAxis,
    as_runtime_value,
    owned_runtime_value,
)
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from arraypipe.source.plane_address import PlaneAddress


class ImagePayloadArtifactKind(SourceContextKind, ArtifactType):
    """Capability of kinds whose payloads are image payloads (images, labels)."""

    payload_shape = ArrayPayloadShape
    participates_in_main_flow_output = True

    @classmethod
    def owned_output(cls, output_value: object) -> object:
        return owned_runtime_value(output_value)

    @classmethod
    def source_image_payload_from_runtime_value(cls, value: object) -> object:
        return value

    @classmethod
    def materialization_image_metadata(cls, value: Any) -> Any:
        return as_runtime_value(cls.materialization_payload(value)).image_metadata


class ImageArtifactRuntimeMixin(ImagePayloadArtifactKind):
    """Runtime contextualization, stacking, and materialization ops for image artifacts."""

    @classmethod
    def measurement_source_names_for_alias(cls, alias: str) -> tuple[str, ...]:
        normalized = alias.strip()
        if not normalized:
            return ()
        parts = tuple(part for part in normalized.split("__") if part)
        return parts or (normalized,)

    @classmethod
    def _output_owns_source_context(
        cls,
        source_payload: Any,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> bool:
        """Return whether an image result already carries complete source identity."""

        if not output_value.owns_complete_source_context(plane_projection):
            return False
        output_surfaces = RuntimeSliceProjection.output_slices(output_value)
        if not all(
            output_surface.metadata.has_complete_source_identity(output_surface)
            for output_surface in output_surfaces
        ):
            return False
        if target.requires_source_slice_identity:
            source_surfaces = RuntimeSliceProjection.output_slices(source_payload)
            return len(output_surfaces) == len(source_surfaces) and all(
                output_surface.metadata.source_provenance.represented_source_identities
                == source_surface.metadata.source_provenance.represented_source_identities
                for source_surface, output_surface in zip(
                    source_surfaces,
                    output_surfaces,
                    strict=True,
                )
            )
        return True

    @classmethod
    def contextualize_projected_image(
        cls,
        source_payload: Any,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        del target
        return output_value.resolve_source_context(
            source_payload,
            plane_projection.as_optional_axis_projection(),
        )

    @classmethod
    def contextualize_aligned(
        cls,
        source_payload: Any,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        projection = RuntimePlaneAxisValueProjection.require_runtime_slice_axis(
            plane_projection.as_optional_axis_projection(),
            output_value.slice_count,
            value_name="Runtime-slice-aligned image output",
        )
        return output_value.map_indexed_slices(
            lambda slice_index, item: cls.contextualize_output(
                RuntimeSliceProjection.value_for_slice(
                    source_payload,
                    projection.selected_plane(slice_index),
                ),
                ArtifactType.unwrap_runtime_value(item),
                target,
                NO_PLANE_OUTPUT_PROJECTION,
            )
        )

    @classmethod
    def contextualize_image(
        cls,
        source_payload: Any,
        output_value: Any,
        target: Any,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> object:
        if target.variable_components:
            output_value = plane_projection.apply_undeclared_plane_axis(output_value)
        if target.collapses_runtime_slices():
            if output_value.declared_plane_axis.one_plane_per_runtime_slice:
                output_value = RuntimeSliceProjection.value_for_singleton_slice(
                    output_value,
                    source_description=f"Image output {target.describe()}",
                )
            if RuntimeSliceProjection.declared_plane_axis(
                source_payload
            ).one_plane_per_runtime_slice:
                source_ref = target.source_context_source()
                if source_ref is None:
                    raise ValueError(
                        f"Image output {target.describe()} consumes a runtime "
                        "stack without a declared source-context relation."
                    )
                collapsed_metadata = (
                    source_payload.metadata.collapse_leading_plane_axis()
                )
                source_payload = collapsed_metadata.with_source_provenance(
                    collapsed_metadata.source_provenance.with_source_image_names(
                        (source_ref.name,)
                    )
                ).attach_source_context_to(output_value)
            plane_projection = NO_PLANE_OUTPUT_PROJECTION
        if cls._output_owns_source_context(
            source_payload,
            output_value,
            target,
            plane_projection,
        ) and not source_payload.requires_output_plane_contextualization(
            output_value,
            plane_projection,
        ):
            return output_value.fill_source_context_from(source_payload)
        return source_payload.contextualize_image_output(output_value, plane_projection)

    @classmethod
    def retained_filename_qualifier(cls, artifact_name: str) -> str:
        """Distinguish named retained images sharing one physical source plane."""
        return artifact_name

    @classmethod
    def projected_materialization_base_path(
        cls,
        *,
        artifact_name: str,
        aggregate_filename: str,
        analysis_output_dir: str | Path,
        image_output_dir: str | Path,
    ) -> Path:
        """Place writer-projected image planes in the pipeline image output."""

        del aggregate_filename, analysis_output_dir
        return Path(image_output_dir) / artifact_name

    @classmethod
    def materialization_base_path(
        cls,
        *,
        descriptor_filename: str,
        source_identity_filename: str,
        analysis_output_dir: str | Path,
        image_output_dir: str | Path,
    ) -> Path:
        """Place source-named scalar images in the pipeline image output."""

        if source_identity_filename:
            return Path(image_output_dir) / source_identity_filename
        return super().materialization_base_path(
            descriptor_filename=descriptor_filename,
            source_identity_filename=source_identity_filename,
            analysis_output_dir=analysis_output_dir,
            image_output_dir=image_output_dir,
        )

    @classmethod
    def runtime_parameter_types(cls) -> tuple[type, ...]:
        return (np.ndarray, RuntimeArrayPayload)

    @classmethod
    def normalize_runtime_payload(
        cls,
        name: str,
        value: object,
    ) -> object:
        """Apply the declared image identity without discarding payload context."""

        def named_payload(payload: Any) -> object:
            metadata = payload.metadata
            return metadata.with_source_provenance(
                metadata.source_provenance.with_derived_source_image_names((name,))
            ).payload_with(payload.data, payload.mask)

        owned: Any = owned_runtime_value(value)
        return owned.map_slices(named_payload)

    @classmethod
    def compose_runtime_values(
        cls,
        values: Sequence[Any],
    ) -> object:
        """Stack image records while preserving payload context."""

        if len(values) == 1:
            return values[0].data
        return cls._stack_runtime_values(values)

    @classmethod
    def compose_runtime_groups(cls, values: Sequence[Any]) -> object:
        """Rebuild the producer's group axis on the producer's memory type."""

        return cls._stack_runtime_values(values)

    @classmethod
    def _stack_runtime_values(
        cls,
        values: Sequence[Any],
    ) -> object:
        components = {value.key.scope.component for value in values}
        if None in components or len(components) != 1:
            raise ValueError(
                "Grouped image composition requires one exact declared component "
                f"axis, got {components!r}."
            )
        payloads = tuple(value.data for value in values)
        return stack_image_payloads(payloads, metadata_mode=RuntimeSlicePlaneAxis)

    @classmethod
    def normalize_group_scoped_payload(
        cls,
        output_plan: Any,
        value: object,
    ) -> object:
        """Consume the singleton image axis represented by the artifact key."""

        projection = RuntimeSliceProjection.preserved_context_for_value(value)
        if projection is None:
            return value
        if projection.axis_size != 1:
            raise ValueError(
                f"Group-scoped scalar artifact {output_plan.name!r} for "
                f"{output_plan.group_scope.component.name!r} cannot retain a declared "
                f"runtime-slice axis of size {projection.axis_size}."
            )
        return RuntimeSliceProjection.value_for_slice(
            value,
            projection.selected_plane(0),
        )

    @classmethod
    def reduce_materialization_records(
        cls,
        *,
        records: tuple[Any, ...],
        output_plan: Any,
    ) -> tuple[Any, ...]:
        if not output_plan.materialization_uses_source_identity_filename():
            return records

        addressed_records: list[tuple[Any, PlaneAddress | None]] = []
        records_by_address: dict[PlaneAddress, list[Any]] = {}
        for record in records:
            metadata = record.materialization_payload().metadata
            source_metadata = metadata.source_component_metadata
            address = (
                None
                if source_metadata is None
                else PlaneAddress.from_complete_source_metadata(source_metadata)
            )
            addressed_records.append((record, address))
            if address is not None:
                records_by_address.setdefault(address, []).append(record)

        reduced_records: list[Any] = []
        emitted_addresses: set[PlaneAddress] = set()
        for record, address in addressed_records:
            if address is None:
                reduced_records.append(record)
                continue
            if address in emitted_addresses:
                continue
            emitted_addresses.add(address)
            reduced_records.append(
                cls._materialization_record_for_scalar_address(
                    output_plan,
                    address,
                    tuple(records_by_address[address]),
                )
            )
        return tuple(reduced_records)

    @classmethod
    def _materialization_record_for_scalar_address(
        cls,
        output_plan: Any,
        address: PlaneAddress,
        records: tuple[Any, ...],
    ) -> Any:
        if len(records) == 1:
            return records[0]

        owner_records = tuple(
            record
            for record in records
            if all(
                address.value_for(component) == value
                for component, value in record.key.scope.source_component_values
            )
        )
        if len(owner_records) != 1:
            raise ValueError(
                "Scalar image materialization requires one execution scope matching "
                f"source address {address!r} for artifact {output_plan.name!r}; "
                f"found {len(owner_records)} among "
                f"{tuple(record.key.scope for record in records)!r}."
            )

        scope_record = owner_records[0]
        scope_payload = scope_record.materialization_payload()
        for record in records:
            payload = record.materialization_payload()
            if not cls._materialization_payloads_are_equivalent(scope_payload, payload):
                raise ValueError(
                    "Conflicting scalar image materialization payloads for source "
                    f"address {address!r} and artifact {output_plan.name!r}: "
                    f"{scope_record.key.scope!r} != {record.key.scope!r}."
                )
        return scope_record

    @staticmethod
    def _materialization_payloads_are_equivalent(left: Any, right: Any) -> bool:
        if left.metadata != right.metadata:
            return False
        left_data = np.asarray(left.data)
        right_data = np.asarray(right.data)
        return left_data.dtype == right_data.dtype and np.array_equal(
            left_data, right_data, equal_nan=True
        )

    @classmethod
    def handle_is_image_payload(cls) -> bool:
        return True

    @classmethod
    def check_artifact_kind(cls) -> None:
        pass
