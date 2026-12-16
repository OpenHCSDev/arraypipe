from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

import zmq
from arraypipe.agent.dto.viewer import (
    ViewerWindowCloseRequest,
    ViewerWindowPresentationRequest,
    ViewerWindowSnapshotRequest,
    ViewerWindowStateRequest,
)
from arraypipe.agent.dto.viewer_measurement_dto import (
    ViewerWindowImageIntensityRequest,
    ViewerWindowIntensityWindowRequest,
    ViewerWindowPolylineMeasurementRequest,
    ViewerWindowRegionMeasurementRequest,
)
from arraypipe.agent.dto.viewer_window_control_request import ViewerWindowControlRequest
from arraypipe.agent.dto.viewer_window_requests import (
    ViewerWindowLayerIsolationRequest,
    ViewerWindowNavigationRequest,
    ViewerWindowPayloadRequest,
)
from arraypipe.runtime.viewer.viewer_control_protocol import (
    ApplicationViewerControlMessageType,
    ViewerControlMessageRequest,
    ViewerRuntimeEndpoint,
)
from arraypipe.runtime.viewer.viewer_protocol import (
    ViewerControlMessageType,
    ViewerControlResponseField,
)
from python_introspect import JsonObject
from zmqruntime.client import EndpointShutdownMode, EndpointShutdownResult, ZMQClient

from arraypipe.application import Application


class ZMQViewerWindowGateway:
    """Viewer gateway backed by the existing ZMQ control socket."""

    def __init__(
        self, context_factory: Callable[[], zmq.Context] = zmq.Context
    ) -> None:
        self._context_factory = context_factory

    def snapshot_window(self, request: ViewerWindowSnapshotRequest) -> JsonObject:
        request = request.start_operation()
        message = {
            ViewerControlResponseField.TYPE.value: ViewerControlMessageType.SCREENSHOT.value,
            ViewerControlResponseField.PAYLOAD.value: request,
        }
        return self._send_control_message(request, message)

    def window_state(self, request: ViewerWindowStateRequest) -> JsonObject:
        message: dict[str, object] = {
            ViewerControlResponseField.TYPE.value: ViewerControlMessageType.STATE.value,
            ViewerControlResponseField.PAYLOAD.value: request.state_controls,
        }
        return self._send_control_message(request, message)

    def window_payloads(self, request: ViewerWindowPayloadRequest) -> JsonObject:
        message: dict[str, object] = {
            ViewerControlResponseField.TYPE.value: ViewerControlMessageType.PAYLOADS.value,
            ViewerControlResponseField.PAYLOAD.value: request.payload_projection,
        }
        return self._send_control_message(request, message)

    def image_intensity(self, request: ViewerWindowImageIntensityRequest) -> JsonObject:
        return self._send_control_message(
            request,
            {
                ViewerControlResponseField.TYPE.value: ViewerControlMessageType.IMAGE_INTENSITY.value,
                ViewerControlResponseField.PAYLOAD.value: request.intensity,
            },
        )

    def presentation_control(self, request: ViewerWindowPresentationRequest) -> JsonObject:
        request = request.start_operation()
        return self._send_control_message(
            request,
            {
                ViewerControlResponseField.TYPE.value: request.message_type,
                ViewerControlResponseField.PAYLOAD.value: request.control_payload,
            },
        )

    def navigate_window(self, request: ViewerWindowNavigationRequest) -> JsonObject:
        message: dict[str, object] = {
            ViewerControlResponseField.TYPE.value: ViewerControlMessageType.NAVIGATE.value,
            ViewerControlResponseField.PAYLOAD.value: request.navigation,
        }
        return self._send_control_message(request, message)

    def isolate_layers(self, request: ViewerWindowLayerIsolationRequest) -> JsonObject:
        message: dict[str, object] = {
            ViewerControlResponseField.TYPE.value: (
                ViewerControlMessageType.ISOLATE_LAYERS.value
            ),
            ViewerControlResponseField.PAYLOAD.value: request.isolation,
        }
        return self._send_control_message(request, message)

    def close_window(self, request: ViewerWindowCloseRequest) -> EndpointShutdownResult:
        return ZMQClient.shutdown_endpoint_on_port(
            port=request.connection.require_port("Viewer close"),
            mode=EndpointShutdownMode.FORCE,
            timeout=request.timeout_ms / 1000.0,
            transport_mode=request.connection.transport_mode,
            host=request.connection.host,
            config=Application.active().zmq_config,
        )

    def apply_intensity_window(
        self,
        request: ViewerWindowIntensityWindowRequest,
    ) -> JsonObject:
        message: dict[str, object] = {
            ViewerControlResponseField.TYPE: (
                ViewerControlMessageType.APPLY_INTENSITY_WINDOW.value
            ),
            ViewerControlResponseField.PAYLOAD.value: request.intensity_window,
        }
        return self._send_control_message(request, message)

    def measure_polyline(
        self, request: ViewerWindowPolylineMeasurementRequest
    ) -> JsonObject:
        return self._send_control_message(
            request,
            {
                ViewerControlResponseField.TYPE.value: ApplicationViewerControlMessageType.MEASURE_POLYLINE.value,
                ViewerControlResponseField.PAYLOAD.value: request.measurement,
            },
        )

    def measure_region(
        self, request: ViewerWindowRegionMeasurementRequest
    ) -> JsonObject:
        return self._send_control_message(
            request,
            {
                ViewerControlResponseField.TYPE.value: ApplicationViewerControlMessageType.MEASURE_REGION.value,
                ViewerControlResponseField.PAYLOAD.value: request.measurement,
            },
        )

    def _send_control_message(
        self,
        request: ViewerWindowControlRequest,
        message: Mapping[str, object],
    ) -> JsonObject:
        zmq_config = Application.active().zmq_config
        wire_request = ViewerControlMessageRequest(
            endpoint=ViewerRuntimeEndpoint(
                transport=request.connection.transport_endpoint(zmq_config),
                config=zmq_config,
            ),
            message_type=message[ViewerControlResponseField.TYPE.value],
            payload=message.get(ViewerControlResponseField.PAYLOAD.value),
            operation_deadline=request.control_deadline(),
        )
        return cast(
            JsonObject,
            dict(wire_request.send(context_factory=self._context_factory).payload),
        )
