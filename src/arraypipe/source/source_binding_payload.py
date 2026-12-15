"""Image-payload projection helpers for NamedSourceBinding."""

from __future__ import annotations

import numpy as np

from arraypipe.axes.axis_declarations import ColourAxis
from arraypipe.dataset_sources.source_bindings import NamedSourceBinding
from arraypipe.payload.image_mask_domain import ImageUnitIntervalIntensityMetadata
from arraypipe.payload.payload_axes import PayloadAxes
from arraypipe.payload.runtime_array_values import RuntimeArrayData
from arraypipe.payload.runtime_image_values import ImagePayload, ImagePayloadMetadata


def apply_loaded_payload(
    binding: NamedSourceBinding,
    payload: RuntimeArrayData,
    source_context,
) -> ImagePayload:
    """Apply a source binding declaration to one freshly loaded source payload."""
    image_payload = ImagePayload.of(payload)
    # The physical context needs the declared channel axis before it
    # admits source geometry. It resolves this binding's axis once.
    metadata = source_context.metadata(image_payload, source_binding=binding)
    return _finalize_loaded_payload(binding, image_payload, metadata)


def _apply_projected_step_payload(
    binding: NamedSourceBinding,
    payload: RuntimeArrayData,
) -> ImagePayload:
    """Apply a source binding declaration to a payload projected from an upstream step."""
    image_payload = ImagePayload.of(payload)
    existing = image_payload.metadata
    metadata = (
        existing
        if existing.has_values
        else ImagePayloadMetadata.for_array_payload(image_payload.data)
    )
    metadata = metadata.replace_fields(
        axes=PayloadAxes.colour_samples(
            binding.source_channel_axis_for_shape(
                np.shape(image_payload.data),
                observed_axis=metadata.axis_position(ColourAxis),
            )
        ),
    )
    return _finalize_loaded_payload(binding, image_payload, metadata)


def _finalize_loaded_payload(
    binding: NamedSourceBinding,
    payload: ImagePayload,
    metadata: ImagePayloadMetadata,
) -> ImagePayload:
    metadata = metadata.replace_fields(
        source_provenance=metadata.source_provenance.with_source_image_names(
            (binding.alias,)
        )
    )
    metadata.axis_index(ColourAxis, payload)

    channel_axis = metadata.axis_position(ColourAxis)
    if channel_axis is None:
        data, colour_axis_position = payload.data, None
    else:
        data, colour_axis_position = binding.artifact_kind.normalize_source_payload(
            payload.data,
            channel_axis,
        )
    if binding.load_as_monochrome and colour_axis_position is not None:
        data = _monochrome_source_data(data, colour_axis_position, metadata)
        colour_axis_position = None
        metadata = metadata.replace_fields(
            unit_interval_intensity=ImageUnitIntervalIntensityMetadata(),
        )
    if binding.load_as_mask:
        data = np.asarray(data, dtype=bool)
        metadata = metadata.replace_fields(
            unit_interval_intensity=ImageUnitIntervalIntensityMetadata(scale=1),
        )

    metadata = metadata.replace_fields(
        axes=PayloadAxes.colour_samples(colour_axis_position)
    )
    return ImagePayload.of(metadata.payload_with(data, payload.mask))


def project_step_input_payload(
    binding: NamedSourceBinding,
    payload: RuntimeArrayData,
) -> ImagePayload:
    """Select current pixels by provenance, then assign this binding's name.

    An existing alias selects its represented current planes before applying
    selectors. A new alias names the selector's current-plane selection.
    Neither case reloads original pixels.
    """
    image_payload = ImagePayload.of(payload)
    metadata = image_payload.metadata
    provenance = metadata.source_provenance
    if not provenance.has_values:
        raise ValueError(
            f"Step-input binding {binding.alias!r} requires source provenance."
        )

    if not provenance.source_plane_count:
        if not binding.selector.matches_provenance(provenance):
            raise ValueError(
                f"Step-input binding {binding.alias!r} selects no current planes."
            )
        selected = image_payload
    else:
        named_planes = provenance.source_plane_selection(binding.alias)
        candidate_planes = (
            range(provenance.source_plane_count)
            if named_planes is None
            else named_planes
        )
        selection = tuple(
            index
            for index in candidate_planes
            if binding.selector.matches_provenance(provenance.for_source_plane(index))
        )
        if not selection:
            raise ValueError(
                f"Step-input binding {binding.alias!r} selects no current planes."
            )
        selected = metadata.project_source_planes(image_payload, selection)
    return _apply_projected_step_payload(binding, selected)


def _monochrome_source_data(
    data: RuntimeArrayData,
    channel_axis: int,
    metadata: ImagePayloadMetadata,
) -> RuntimeArrayData:
    """Convert declared RGB channels using the source intensity domain."""
    normalized = metadata.payload_with(data).normalize_intensity_payload(
        dtype=np.float32,
    )
    rgb = np.moveaxis(np.asarray(normalized.data), channel_axis, -1)[..., :3]
    if np.all(rgb == rgb[..., :1]):
        return np.ascontiguousarray(rgb[..., 0])

    coeffs = np.array([0.2125, 0.7154, 0.0721], dtype=rgb.dtype)
    return rgb @ coeffs
