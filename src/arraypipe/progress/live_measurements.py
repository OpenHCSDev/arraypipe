"""Domain-agnostic live measurement progress payload models (L1 kernel)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.progress.types import ProgressContextPayload


DEFAULT_LIVE_MEASUREMENT_ROW_LIMIT = 50
DEFAULT_LIVE_MEASUREMENT_COLUMN_LIMIT = 64
DEFAULT_LIVE_MEASUREMENT_PREVIEW_LIMIT = 8


@dataclass(frozen=True, slots=True)
class MeasurementRowOwnershipFields:
    """Shared optional object and source-image ownership fields."""

    object_name: str | None = None
    source_image_name: str | None = None


class LiveMeasurementPayloadError(ValueError):
    """Raised when a live-measurement progress context is malformed."""


@dataclass(frozen=True)
class LiveMeasurementRowPreview:
    """Bounded row preview plus full row count for one measurement table."""

    rows: tuple[Mapping[str, Any], ...]
    row_count: int


@dataclass(frozen=True, kw_only=True)
class LiveMeasurementTablePreview(
    MeasurementRowOwnershipFields,
    LiveMeasurementRowPreview,
):
    """Bounded row preview for one measurement artifact write."""

    address: RuntimeArtifactAddress
    columns: tuple[str, ...]
    truncated_rows: bool
    truncated_columns: bool
    materialized_locations: tuple[RuntimeArtifactLocation, ...] = ()


@dataclass(frozen=True)
class LiveMeasurementProgressPayload(ProgressContextPayload):
    """Live measurement preview payload stored inside ProgressEvent.context."""

    context_key: ClassVar[str] = "live_measurements"
    malformed_error: ClassVar[type[ValueError]] = LiveMeasurementPayloadError

    previews: tuple[LiveMeasurementTablePreview, ...]
    preview_count: int
    truncated_previews: bool


__all__ = [
    "DEFAULT_LIVE_MEASUREMENT_COLUMN_LIMIT",
    "DEFAULT_LIVE_MEASUREMENT_PREVIEW_LIMIT",
    "DEFAULT_LIVE_MEASUREMENT_ROW_LIMIT",
    "LiveMeasurementPayloadError",
    "LiveMeasurementProgressPayload",
    "LiveMeasurementRowPreview",
    "LiveMeasurementTablePreview",
    "MeasurementRowOwnershipFields",
]
