"""Core viewer window transport operations: snapshots, state, payloads, navigation, and layer isolation."""

from __future__ import annotations

from dataclasses import replace

from arraypipe.agent.dto.viewer import (
    ViewerWindowCloseRequest,
    ViewerWindowLayerIsolationResult,
    ViewerWindowNavigationResult,
    ViewerWindowPayloadResult,
    ViewerWindowPresentationRequest,
    ViewerWindowPresentationResult,
    ViewerWindowSnapshotRequest,
    ViewerWindowSnapshotResult,
    ViewerWindowStateRequest,
    ViewerWindowStateResult,
)
from arraypipe.agent.dto.viewer_window_requests import (
    ViewerWindowLayerIsolationRequest,
    ViewerWindowNavigationRequest,
    ViewerWindowPayloadRequest,
    ViewerWindowProbeResult,
    viewer_window_probe_from_state,
)
from arraypipe.agent.path_policy import AgentPathPolicy, AgentPathPolicyError
from arraypipe.agent.services.viewer_response_payload import ViewerControlResponsePayload
from arraypipe.agent.services.viewer_window_gateway import (
    ViewerWindowGatewayABC,
    ZMQViewerWindowGateway,
)
from arraypipe.agent.services.viewer_window_response_decoding import (
    ViewerWindowResponseDecodingMixin,
    _VIEWER_BOUNDARY_ERRORS,
    _VIEWER_GATEWAY_ERRORS,
    _VIEWER_RESPONSE_ERRORS,
)
from arraypipe.runtime.viewer.viewer_protocol import ViewerLayerIsolationField
from formbridge.contracts import AgentError
from zmqruntime.client import EndpointShutdownResult


class ViewerWindowCoreService(ViewerWindowResponseDecodingMixin):
    """Owns viewer gateway binding and core state/payload/navigation/snapshot requests."""

    def __init__(
        self,
        gateway: ViewerWindowGatewayABC | None = None,
        path_policy: AgentPathPolicy | None = None,
    ) -> None:
        if gateway is None:
            self._gateway: ViewerWindowGatewayABC = ZMQViewerWindowGateway()
        else:
            self._gateway = gateway
        self._path_policy = path_policy or AgentPathPolicy.from_environment()

    def snapshot_window(
        self,
        request: ViewerWindowSnapshotRequest,
    ) -> ViewerWindowSnapshotResult:
        try:
            request = self._writable_snapshot_request(request)
        except AgentPathPolicyError as exc:
            return ViewerWindowSnapshotResult.from_request_error(
                request=request,
                error=exc.to_agent_error(),
            )
        connection = request.connection
        try:
            response = self._gateway.snapshot_window(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowSnapshotResult.from_request_error(
                request=request,
                error=AgentError.from_exception("viewer_window_snapshot_failed", exc),
            )

        try:
            return self._snapshot_result_from_response(
                connection=connection,
                request=request,
                response=response,
            )
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowSnapshotResult.from_request_error(
                request=request,
                error=AgentError.from_exception(
                    "viewer_window_snapshot_response_invalid", exc
                ),
            )

    def close_window(self, request: ViewerWindowCloseRequest) -> EndpointShutdownResult:
        """Close one explicitly confirmed viewer through the generic endpoint owner."""

        return self._gateway.close_window(request)

    def _writable_snapshot_request(
        self,
        request: ViewerWindowSnapshotRequest,
    ) -> ViewerWindowSnapshotRequest:
        return replace(
            request,
            output_dir_path=str(
                self._path_policy.assert_writable(request.output_dir_path)
            ),
        )

    def window_state(
        self,
        request: ViewerWindowStateRequest,
    ) -> ViewerWindowStateResult:
        connection = request.connection
        try:
            response = self._gateway.window_state(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowStateResult.from_error(
                connection=connection,
                error=AgentError.from_exception("viewer_window_state_failed", exc),
            )

        try:
            return self._state_result_from_response(
                connection=connection,
                response=response,
                include_response=request.include_response,
            )
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowStateResult.from_error(
                connection=connection,
                error=AgentError.from_exception(
                    "viewer_window_state_response_invalid", exc
                ),
            )

    def probe_window(
        self,
        request: ViewerWindowStateRequest,
    ) -> ViewerWindowProbeResult:
        state = self.window_state(request)
        return viewer_window_probe_from_state(state)

    def window_payloads(
        self,
        request: ViewerWindowPayloadRequest,
    ) -> ViewerWindowPayloadResult:
        connection = request.connection
        try:
            response = self._gateway.window_payloads(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowPayloadResult.from_error(
                connection=connection,
                error=AgentError.from_exception("viewer_window_payloads_failed", exc),
            )

        try:
            return self._payload_result_from_response(
                connection=connection,
                response=response,
                include_response=request.include_response,
            )
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowPayloadResult.from_error(
                connection=connection,
                error=AgentError.from_exception(
                    "viewer_window_payloads_response_invalid", exc
                ),
            )

    def presentation(
        self, request: ViewerWindowPresentationRequest
    ) -> ViewerWindowPresentationResult:
        try:
            response = self._gateway.presentation_control(request)
            return request.result_type.from_native_response(
                request.connection, response,
            ).admit_request(request)
        except _VIEWER_BOUNDARY_ERRORS as error:
            return request.result_type.from_error(
                connection=request.connection,
                error=AgentError.from_exception("viewer_presentation_failed", error),
            )

    def navigate_window(
        self,
        request: ViewerWindowNavigationRequest,
    ) -> ViewerWindowNavigationResult:
        connection = request.connection
        try:
            response = self._gateway.navigate_window(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowNavigationResult.from_error(
                connection=connection,
                error=AgentError.from_exception("viewer_window_navigation_failed", exc),
            )

        try:
            return self._navigation_result_from_response(
                connection=connection,
                request=request,
                response=response,
            )
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowNavigationResult.from_error(
                connection=connection,
                error=AgentError.from_exception(
                    "viewer_window_navigation_response_invalid", exc
                ),
            )

    def isolate_layers(
        self,
        request: ViewerWindowLayerIsolationRequest,
    ) -> ViewerWindowLayerIsolationResult:
        try:
            response = self._gateway.isolate_layers(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowLayerIsolationResult.from_error(
                connection=request.connection,
                error=AgentError.from_exception(
                    "viewer_layer_isolation_failed",
                    exc,
                ),
            )

        try:
            state = self._state_result_from_response(
                connection=request.connection,
                response=response,
                include_response=False,
            )
            if state.errors:
                return ViewerWindowLayerIsolationResult.from_state(
                    connection=request.connection,
                    state=state,
                )
            reader = ViewerControlResponsePayload(response)
            mounted_layers = tuple(layer for layer in state.layers if layer.mounted)
            missing_routes = reader.required_typed_tuple(
                ViewerLayerIsolationField.MISSING_ROUTE_KEYS,
                str,
            )
            errors = (
                (
                    AgentError(
                        code="viewer_layer_route_missing",
                        message=(
                            "Viewer layer route key(s) are not mounted: "
                            + ", ".join(missing_routes)
                        ),
                    ),
                )
                if missing_routes
                else ()
            )
            return ViewerWindowLayerIsolationResult.from_state(
                connection=request.connection,
                state=state,
                applied=reader.required_scalar(
                    ViewerLayerIsolationField.APPLIED,
                    bool,
                    "a boolean",
                ),
                selected_route_key=request.isolation.selected_route,
                visible_route_keys=tuple(
                    layer.route_key for layer in mounted_layers if layer.visible
                ),
                hidden_route_keys=tuple(
                    layer.route_key for layer in mounted_layers if not layer.visible
                ),
                missing_route_keys=missing_routes,
                changed_route_count=reader.required_scalar(
                    ViewerLayerIsolationField.CHANGED_ROUTE_COUNT,
                    int,
                    "an integer",
                ),
                layer_count=len(mounted_layers),
                active_dimension_label_route=state.active_dimension_label_route,
                current_step=state.current_step,
                axis_labels=state.axis_labels,
                available_layers=self._layer_visibility_records(mounted_layers),
                visible_layers=self._layer_visibility_records(
                    tuple(layer for layer in mounted_layers if layer.visible)
                ),
                errors=errors,
            )
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowLayerIsolationResult.from_error(
                connection=request.connection,
                error=AgentError.from_exception(
                    "viewer_layer_isolation_response_invalid",
                    exc,
                ),
            )
