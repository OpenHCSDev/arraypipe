"""Runtime image-payload artifact operations and plane-projection contextualization."""

from __future__ import annotations

from typing import Any, ClassVar

from arraypipe.artifact_store.runtime_artifact_values import RuntimeValue
from arraypipe.artifacts.kinds import ArtifactType
from arraypipe.artifacts.plane_provenance import PlaneMetadata
from arraypipe.artifacts.plans import ArtifactOutputPlan
from arraypipe.axes.component_group_scope import RuntimeExecutionAxisScope
from arraypipe.payload.runtime_array_values import ArrayPayloadShape
from arraypipe.payload.runtime_plane_projection import (
    NO_PLANE_OUTPUT_PROJECTION,
    RuntimePlaneAxisProjector,
    RuntimePlaneAxisValueProjection,
    RuntimePlaneOutputProjection,
    RuntimeSlicePlaneAxis,
    RuntimeSliceProjectableValue,
    as_runtime_value,
    owned_runtime_value,
)
from arraypipe.payload.runtime_projection_source_identity import (
    preserve_declared_image_payload_axis,
)
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection


_PROJECTOR_CONTEXTUALIZERS: dict[type[ArtifactType], Any] = {}
_IMAGE_METADATA_KINDS: dict[type[ArtifactType], Any] = {}


def register_projector_contextualizer(
    artifact_type: type[ArtifactType],
    contextualizer: Any,
) -> None:
    """Register an L3 plane-projector contextualizer for ``artifact_type``."""
    _PROJECTOR_CONTEXTUALIZERS[artifact_type] = contextualizer


def contextualize_projected_output_for_kind(
    kind: type[ArtifactType],
    source_payload: object,
    output_value: object,
    target: Any,
    plane_projector: RuntimePlaneAxisProjector,
) -> object:
    """Resolve plane projection and contextualize ``output_value`` for ``kind``."""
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
    return RuntimeSliceProjection.contextualized_output(
        kind,
        kind.owned_output(output_value),
        source_payload,
        target,
        NO_PLANE_OUTPUT_PROJECTION
        if plane_projection is None
        else plane_projection,
    )


class SourceContextKind:
    """Capability of a kind whose payloads receive the source payload's context."""

    carries_source_image_context: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _PROJECTOR_CONTEXTUALIZERS[cls] = cls.contextualize_output_from_projector  # type: ignore[index]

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
            owned_runtime_value(output_value),
            source_payload,
            target,
            plane_projection,
        )

    @classmethod
    def contextualize_value(
        cls,
        source_payload: object,
        output_value: Any,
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
        """Contextualize returned output against ``plane_projector``."""
        return contextualize_projected_output_for_kind(
            cls,  # type: ignore[arg-type]
            source_payload,
            output_value,
            target,
            plane_projector,
        )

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


def contextualize_artifact_output_from_projector(
    artifact_type: type[ArtifactType],
    source_payload: object,
    output_value: object,
    target: Any,
    plane_projector: RuntimePlaneAxisProjector,
) -> object:
    """Contextualize ``output_value`` when ``artifact_type`` participates in plane projection."""
    contextualizer = _PROJECTOR_CONTEXTUALIZERS.get(artifact_type)
    if contextualizer is None:
        return output_value
    return contextualizer(source_payload, output_value, target, plane_projector)


def normalize_output_from_projector(
    output_plan: ArtifactOutputPlan,
    value: object,
    *,
    source_payload: object,
    plane_projector: RuntimePlaneAxisProjector,
    execution_scope: RuntimeExecutionAxisScope,
    materialization_source_metadata: PlaneMetadata | None = None,
) -> RuntimeValue:
    """Contextualize one array-step output against a plane projector, then normalize it."""
    contextualized = contextualize_artifact_output_from_projector(
        output_plan.artifact_type,
        source_payload,
        value,
        output_plan,
        plane_projector,
    )
    return RuntimeValue.normalize_for_execution_scope(
        output_plan,
        contextualized,
        execution_scope=execution_scope,
        materialization_source_metadata=materialization_source_metadata,
    )


def materialization_metadata(
    output_plan: ArtifactOutputPlan,
    value: RuntimeValue,
) -> Any:
    """Derive filename metadata from the declared naming source."""
    metadata_reader = _IMAGE_METADATA_KINDS.get(output_plan.artifact_type)
    payload_metadata: Any = (
        metadata_reader(value)
        if metadata_reader is not None
        else RuntimeSliceProjectableValue.default_image_metadata()
    )
    if output_plan.names_files_from_independent_source():
        source_metadata = value.materialization_source_metadata
        if source_metadata is None:
            raise ValueError(
                f"Artifact output {output_plan.ref()!r} declares independent "
                f"materialization source {output_plan.materialization_source()!r}, "
                "but its runtime value carries no materialization-source "
                "metadata."
            )
        return payload_metadata.with_source_provenance(
            source_metadata.source_provenance
        )
    return payload_metadata


class ImagePayloadArtifactKind(SourceContextKind, ArtifactType):
    """Capability of kinds whose payloads are image payloads (images, labels)."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _IMAGE_METADATA_KINDS[cls] = cls.materialization_image_metadata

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
