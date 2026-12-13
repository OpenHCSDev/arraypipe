"""Response decoding and shared boundary error definitions for viewer window interactions."""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from typing import ClassVar

import zmq
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.execution import ExecutionConnectionSpec
from arraypipe.agent.dto.viewer import (
    ViewerWindowLayerState,
    ViewerWindowLayerVisibilityRecord,
    ViewerWindowNavigationResult,
    ViewerWindowPayloadRecord,
    ViewerWindowPayloadResult,
    ViewerWindowSnapshotRequest,
    ViewerWindowSnapshotResult,
    ViewerWindowStateResult,
)
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowNavigationRequest
from arraypipe.agent.services.viewer_response_payload import (
    ViewerControlResponsePayload,
    ViewerResponsePayload,
)
from arraypipe.runtime.viewer.viewer_control_options import ViewerNativeDimensions
from arraypipe.runtime.viewer.viewer_control_protocol import ViewerControlField
from formbridge.contracts import AgentError, AgentResourceRef
from formbridge.services.window_snapshot import (
    WindowSnapshotCaptureSpec,
    WindowVisualObservation,
)
from python_introspect import JsonObject, dataclass_from_mapping
from zmqruntime.viewer_protocol import ViewerNativeViewportPresentation


_VIEWER_GATEWAY_ERRORS: tuple[type[Exception], ...] = (
    zmq.ZMQError,
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    pickle.PickleError,
)
_VIEWER_RESPONSE_ERRORS: tuple[type[Exception], ...] = (
    KeyError,
    TypeError,
    ValueError,
    RuntimeError,
)
_VIEWER_BOUNDARY_ERRORS: tuple[type[Exception], ...] = (
    *_VIEWER_GATEWAY_ERRORS,
    *_VIEWER_RESPONSE_ERRORS,
)


class ViewerWindowResponseDecodingMixin:
    """Decode viewer control responses into typed agent viewer DTO results."""

    SUCCESS_STATUS: ClassVar[str] = "success"
    payload_record_type: ClassVar[type[ViewerWindowPayloadRecord]] = ViewerWindowPayloadRecord

    def _snapshot_result_from_response(
        self,
        *,
        connection: ExecutionConnectionSpec,
        request: ViewerWindowSnapshotRequest,
        response: JsonObject,
    ) -> ViewerWindowSnapshotResult:
        reader = ViewerControlResponsePayload(response)
        observation = reader.optional_typed("observation", WindowVisualObservation)
        if reader.status != self.SUCCESS_STATUS:
            return ViewerWindowSnapshotResult.from_request_error(
                request=request,
                error=AgentError(
                    code="viewer_window_snapshot_failed",
                    message=reader.error_message(),
                ),
                observation=observation,
            )
        response_snapshot = response.get(ViewerControlField.SNAPSHOT.value)
        if not isinstance(response_snapshot, WindowSnapshotCaptureSpec):
            raise TypeError(
                "Viewer screenshot response must carry its nominal snapshot contract."
            )
        if not response_snapshot.same_capture_contract(request):
            return ViewerWindowSnapshotResult.from_request_error(
                request=request,
                error=AgentError(
                    code="viewer_window_snapshot_contract_mismatch",
                    message=(
                        "Viewer screenshot response snapshot contract did not match "
                        "the request snapshot contract."
                    ),
                ),
                observation=observation,
            )

        request.frame_condition.validate_observation(observation)
        viewer = reader.required_child(ViewerControlField.VIEWER).viewer_descriptor()
        resource_payload = reader.required_mapping(ViewerControlField.RESOURCE)
        return ViewerWindowSnapshotResult(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            **request.capture_fields(),
            captured=True,
            observation=observation,
            resource=dataclass_from_mapping(AgentResourceRef, resource_payload),
            viewer=viewer,
            width=reader.optional_typed(ViewerControlField.WIDTH, int),
            height=reader.optional_typed(ViewerControlField.HEIGHT, int),
            response=response,
        )

    def _state_result_from_response(
        self,
        *,
        connection: ExecutionConnectionSpec,
        response: JsonObject,
        include_response: bool = True,
    ) -> ViewerWindowStateResult:
        reader = ViewerControlResponsePayload(response)
        errors: tuple[AgentError, ...] = ()
        if reader.status != self.SUCCESS_STATUS:
            error = AgentError(
                code="viewer_window_state_failed",
                message=reader.error_message(),
            )
            if ViewerControlField.VIEWER.value not in response:
                return ViewerWindowStateResult.from_error(
                    connection=connection, error=error
                )
            errors = (error,)

        header = reader.window_header()
        return ViewerWindowStateResult(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            observed=True,
            errors=errors,
            viewer=header.viewer,
            layer_count=header.layer_count,
            layers=tuple(
                ViewerResponsePayload.from_value(
                    layer_payload,
                    entry_label="Viewer layer state entries",
                ).layer_state()
                for layer_payload in header.layer_payloads
            ),
            native_viewport=(
                None
                if response.get(ViewerControlField.NATIVE_VIEWPORT.value) is None
                else ViewerNativeViewportPresentation.from_wire_mapping(
                    reader.required_mapping(ViewerControlField.NATIVE_VIEWPORT)
                )
            ),
            native_dimensions=dataclass_from_mapping(
                ViewerNativeDimensions,
                reader.required_mapping(ViewerControlField.NATIVE_DIMENSIONS),
            ),
            active_dimension_label_route=reader.optional_typed(
                ViewerControlField.ACTIVE_DIMENSION_LABEL_ROUTE,
                str,
            ),
            viewer_ndim=reader.required_scalar(
                ViewerControlField.VIEWER_NDIM, int, "an integer"
            ),
            current_step=reader.required_typed_tuple(
                ViewerControlField.CURRENT_STEP,
                int,
            ),
            axis_labels=reader.required_typed_tuple(
                ViewerControlField.AXIS_LABELS,
                str,
            ),
            component_group_count=reader.required_scalar(
                ViewerControlField.COMPONENT_GROUP_COUNT,
                int,
                "an integer",
            ),
            component_item_count=reader.required_scalar(
                ViewerControlField.COMPONENT_ITEM_COUNT,
                int,
                "an integer",
            ),
            response=response if include_response else {},
        )

    def _navigation_result_from_response(
        self,
        *,
        connection: ExecutionConnectionSpec,
        request: ViewerWindowNavigationRequest,
        response: JsonObject,
    ) -> ViewerWindowNavigationResult:
        reader = ViewerControlResponsePayload(response)
        if reader.status != self.SUCCESS_STATUS:
            return ViewerWindowNavigationResult.from_error(
                connection=connection,
                error=AgentError(
                    code="viewer_window_navigation_failed",
                    message=reader.error_message(),
                ),
            )

        state = self._state_result_from_response(
            connection=connection,
            response=response,
        )
        target_layer = next(
            (
                layer
                for layer in state.layers
                if layer.route_key == request.navigation.route_key
            ),
            None,
        )
        return ViewerWindowNavigationResult(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            observed=state.observed,
            viewer=state.viewer,
            route_key=request.navigation.route_key,
            visible=target_layer.visible if target_layer is not None else None,
            selected=target_layer.selected if target_layer is not None else None,
            data_index=request.navigation.data_index,
            native_dimensions=state.native_dimensions,
            feature_row_count=(
                target_layer.feature_row_count if target_layer is not None else 0
            ),
            selected_data_indices=(
                target_layer.selected_data_indices if target_layer is not None else ()
            ),
            active_dimension_label_route=state.active_dimension_label_route,
            current_step=state.current_step,
            axis_labels=state.axis_labels,
            available_layers=self._layer_visibility_records(state.layers),
            errors=state.errors,
            warnings=state.warnings,
        )

    @staticmethod
    def _layer_visibility_records(
        layers: Sequence[ViewerWindowLayerState],
    ) -> tuple[ViewerWindowLayerVisibilityRecord, ...]:
        """Project the viewer-owned mounted layer graph for mutation results."""

        return tuple(
            ViewerWindowLayerVisibilityRecord(
                route_key=layer.route_key,
                title=layer.title,
                visible=layer.visible,
                selected=layer.selected,
            )
            for layer in layers
            if layer.mounted
        )

    def _payload_result_from_response(
        self,
        *,
        connection: ExecutionConnectionSpec,
        response: JsonObject,
        include_response: bool = True,
    ) -> ViewerWindowPayloadResult:
        reader = ViewerControlResponsePayload(response)
        if reader.status != self.SUCCESS_STATUS:
            return ViewerWindowPayloadResult.from_error(
                connection=connection,
                error=AgentError(
                    code="viewer_window_payloads_failed",
                    message=reader.error_message(),
                ),
            )

        header = reader.window_header()
        return ViewerWindowPayloadResult(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            observed=True,
            viewer=header.viewer,
            layer_count=header.layer_count,
            layers=tuple(
                ViewerResponsePayload.from_value(
                    layer_payload,
                    entry_label="Viewer layer payload entries",
                ).layer_payloads(payload_record_type=self.payload_record_type)
                for layer_payload in header.layer_payloads
            ),
            response=response if include_response else {},
        )
