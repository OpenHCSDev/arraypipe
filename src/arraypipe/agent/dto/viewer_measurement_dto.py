from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Self

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.execution_connection import ExecutionConnectionFields
from arraypipe.agent.dto.viewer_dto_bases import (
    ObservedAppliedResultFields,
    ObservedResultFields,
    ObservedRouteFields,
    ViewerWindowObservedErrorResultMixin,
)
from arraypipe.agent.dto.viewer_window_control_request import ViewerWindowControlRequest
from arraypipe.runtime.viewer.viewer_controls import (
    ViewerIntensityWindowControlOptions,
    ViewerPolylineControlOptions,
    ViewerRegionControlOptions,
)
from arraypipe.runtime.viewer.viewer_measurement_controls import (
    ViewerMeasurementCoordinates,
    ViewerPolylineMeasurement,
    ViewerRegionMeasurement,
)
from python_introspect import JsonObject
from zmqruntime.viewer_protocol import (
    ViewerImageIntensityControlOptions,
    ViewerNativeImageIntensityPresentation,
)

from formbridge.contracts import (
    AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY,
    AgentError,
    AgentResultEnvelope,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowImageIntensityRequest(ViewerWindowControlRequest):
    """Apply a complete native presentation to one mounted image route."""

    intensity: ViewerImageIntensityControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowIntensityWindowRequest(ViewerWindowControlRequest):
    """Apply a route-global window over payloads matching semantic coordinates."""

    intensity_window: ViewerIntensityWindowControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowPolylineMeasurementRequest(ViewerWindowControlRequest):
    measurement: ViewerPolylineControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowRegionMeasurementRequest(ViewerWindowControlRequest):
    measurement: ViewerRegionControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )


@dataclass(frozen=True, kw_only=True)
class ViewerWindowMeasurementResultBase(
    ObservedResultFields,
    ViewerWindowObservedErrorResultMixin,
    AgentResultEnvelope,
    ExecutionConnectionFields,
):
    """Shared observed envelope and optional coordinates for viewer measurement results."""

    coordinates: ViewerMeasurementCoordinates | None = None


@dataclass(frozen=True, slots=True)
class ViewerWindowPolylineMeasurementResult(ViewerWindowMeasurementResultBase):
    registry_key: ClassVar[str] = "polyline_measurement"
    measurement: ViewerPolylineMeasurement | None = None


@dataclass(frozen=True, slots=True)
class ViewerWindowRegionMeasurementResult(ViewerWindowMeasurementResultBase):
    registry_key: ClassVar[str] = "region_measurement"
    measurement: ViewerRegionMeasurement | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowImageIntensityResult(
    ObservedAppliedResultFields,
    ObservedRouteFields,
    ViewerWindowObservedErrorResultMixin,
    AgentResultEnvelope,
    ExecutionConnectionFields,
):
    registry_key: ClassVar[str] = "image_intensity"

    native_intensity: ViewerNativeImageIntensityPresentation | None = None


@dataclass(frozen=True, slots=True)
class ViewerWindowIntensityPayloadIdentity:
    """Auditable routed payload record used for an intensity window."""

    path: str
    components: JsonObject = field(default_factory=dict)
    axis_indices: tuple[int, ...] = ()
    aggregate_axis_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowIntensityWindowResult(
    AgentResultEnvelope,
    ExecutionConnectionFields,
):
    """Typed outcome of one route-global native viewer contrast mutation."""

    applied: bool
    route_key: str
    axis_indices: dict[str, int] = field(default_factory=dict)
    requested_percentiles: tuple[float, float] = (1.0, 99.0)
    resolved_limits: tuple[float, float] | None = None
    matched_payload_count: int = 0
    matched_payload_identities: tuple[ViewerWindowIntensityPayloadIdentity, ...] = ()
    contributing_payload_count: int = 0
    contributing_pixel_count: int = 0

    def require_applied_contribution(self) -> Self:
        """Require matched identities and positive finite contributing data."""
        if self.matched_payload_count != len(self.matched_payload_identities):
            raise ValueError(
                "Viewer intensity-window matched payload count does not match "
                "its identity records."
            )
        if self.contributing_payload_count > self.matched_payload_count:
            raise ValueError(
                "Viewer intensity-window contributing payload count exceeds "
                "the matched payload count."
            )
        if min(
            self.matched_payload_count,
            self.contributing_payload_count,
            self.contributing_pixel_count,
        ) <= 0:
            raise ValueError(
                "A successful viewer intensity window requires matched and "
                "finite contributing payload data."
            )
        return self

    @classmethod
    def from_request_error(
        cls,
        *,
        request: ViewerWindowIntensityWindowRequest,
        error: AgentError,
    ) -> Self:
        controls = request.intensity_window
        return cls(
            schema_version=SCHEMA_VERSION,
            connection=request.connection,
            applied=False,
            route_key=controls.route_key,
            axis_indices=dict(controls.axis_indices),
            requested_percentiles=(
                float(controls.low_percentile),
                float(controls.high_percentile),
            ),
            errors=(error,),
        )
