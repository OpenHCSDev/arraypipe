"""Agent service for running viewer window interactions."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import zmq
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.viewer import ViewerWindowStateRequest
from arraypipe.agent.dto.viewer_measurement_dto import (
    ViewerWindowImageIntensityRequest,
    ViewerWindowImageIntensityResult,
    ViewerWindowIntensityWindowRequest,
    ViewerWindowIntensityWindowResult,
    ViewerWindowPolylineMeasurementRequest,
    ViewerWindowPolylineMeasurementResult,
    ViewerWindowRegionMeasurementRequest,
    ViewerWindowRegionMeasurementResult,
)
from arraypipe.agent.dto.viewer_sample_roi_dto import (
    ViewerWindowImageSampleRecord,
    ViewerWindowImageSampleRequest,
    ViewerWindowImageSampleResult,
    ViewerWindowRoiExample,
    ViewerWindowRoiMetadataFields,
    ViewerWindowRoiNumericStatistics,
    ViewerWindowRoiPayloadSummary,
    ViewerWindowRoiSummaryRequest,
    ViewerWindowRoiSummaryResult,
)
from arraypipe.agent.dto.viewer_validation_dto import (
    ViewerWindowValidationRequest,
    ViewerWindowValidationSummaryResult,
)
from arraypipe.agent.services.viewer_response_payload import (
    ViewerControlResponsePayload,
    ViewerResponsePayload,
)
from arraypipe.agent.services.viewer_window_validation import ViewerWindowValidationAuthority
from arraypipe.runtime.viewer.viewer_payload_summary import (
    ViewerPayloadContent,
    semantic_roi_identity_from_metadata,
)
from arraypipe.runtime.viewer.viewer_protocol import (
    ViewerControlResponseField,
    ViewerIntensityWindowField,
)
from formbridge.contracts import AgentError, AgentWarning
from python_introspect import (
    JsonValue,
    dataclass_from_mapping,
    project_dataclass,
)
from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.agent.path_policy import AgentPathPolicyError
from zmqruntime.client import EndpointShutdownResult
from arraypipe.runtime.viewer.viewer_protocol import ViewerLayerIsolationField
from arraypipe.agent.dto.viewer import ViewerWindowCloseRequest
from arraypipe.agent.services.viewer_window_gateway import ViewerWindowGatewayABC
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowLayerIsolationRequest
from arraypipe.agent.dto.viewer import ViewerWindowLayerIsolationResult
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowNavigationRequest
from arraypipe.agent.dto.viewer import ViewerWindowNavigationResult
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowPayloadRequest
from arraypipe.agent.dto.viewer import ViewerWindowPayloadResult
from arraypipe.agent.dto.viewer import ViewerWindowPresentationRequest
from arraypipe.agent.dto.viewer import ViewerWindowPresentationResult
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowProbeResult
from arraypipe.agent.dto.viewer import ViewerWindowSnapshotRequest
from arraypipe.agent.dto.viewer import ViewerWindowSnapshotResult
from arraypipe.agent.dto.viewer import ViewerWindowStateResult
from arraypipe.agent.services.viewer_window_gateway import ZMQViewerWindowGateway
from dataclasses import replace
from arraypipe.agent.dto.viewer_window_requests import viewer_window_probe_from_state
from formbridge.contracts import AgentResourceRef
from typing import ClassVar
from arraypipe.agent.dto.execution import ExecutionConnectionSpec
from python_introspect import JsonObject
from collections.abc import Sequence
from arraypipe.runtime.viewer.viewer_control_protocol import ViewerControlField
from arraypipe.runtime.viewer.viewer_control_options import ViewerNativeDimensions
from zmqruntime.viewer_protocol import ViewerNativeViewportPresentation
from arraypipe.agent.dto.viewer import ViewerWindowLayerState
from arraypipe.agent.dto.viewer import ViewerWindowLayerVisibilityRecord
from arraypipe.agent.dto.viewer import ViewerWindowPayloadRecord
from formbridge.services.window_snapshot import WindowSnapshotCaptureSpec
from formbridge.services.window_snapshot import WindowVisualObservation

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


MeasurementRequestT = TypeVar(
    "MeasurementRequestT",
    ViewerWindowPolylineMeasurementRequest,
    ViewerWindowRegionMeasurementRequest,
)
MeasurementResultT = TypeVar(
    "MeasurementResultT",
    ViewerWindowPolylineMeasurementResult,
    ViewerWindowRegionMeasurementResult,
)


@dataclass(frozen=True, kw_only=True)
class _ViewerWindowRoiMetadata(ViewerWindowRoiMetadataFields):
    centroid: JsonValue = None
    bbox: JsonValue = None

    @classmethod
    def from_mapping(cls, metadata: Mapping[str, JsonValue]) -> _ViewerWindowRoiMetadata:
        return cls(
            label=metadata.get("label"),
            area=metadata.get("area"),
            centroid=metadata.get("centroid"),
            bbox=metadata.get("bbox"),
            perimeter=metadata.get("perimeter"),
            source_spatial_shape_yx=metadata.get("source_spatial_shape_yx"),
        )


class ViewerWindowService:
    """Expose running viewer windows through bounded agent resources."""

    SUCCESS_STATUS: ClassVar[str] = "success"
    payload_record_type: ClassVar[type[ViewerWindowPayloadRecord]] = ViewerWindowPayloadRecord
    def image_intensity(
        self,
        request: ViewerWindowImageIntensityRequest,
    ) -> ViewerWindowImageIntensityResult:
        try:
            response = self._gateway.image_intensity(request)
            state = self._state_result_from_response(
                connection=request.connection,
                response=response,
                include_response=False,
            )
            target = next(
                (
                    layer
                    for layer in state.layers
                    if layer.route_key == request.intensity.route_key
                ),
                None,
            )
            if not state.errors:
                if target is None:
                    raise ValueError(
                        "Native image intensity acknowledgement has no mounted image snapshot."
                    )
                target.require_mounted_native_intensity()
            return ViewerWindowImageIntensityResult(
                schema_version=SCHEMA_VERSION,
                connection=request.connection,
                observed=state.observed,
                applied=not state.errors,
                route_key=target.route_key if target is not None else None,
                native_intensity=(
                    target.native_intensity if target is not None else None
                ),
                errors=state.errors,
                warnings=state.warnings,
            )
        except _VIEWER_BOUNDARY_ERRORS as exc:
            return ViewerWindowImageIntensityResult.from_error(
                connection=request.connection,
                error=AgentError.from_exception("viewer_image_intensity_failed", exc),
            )

    def measure_polyline(
        self, request: ViewerWindowPolylineMeasurementRequest
    ) -> ViewerWindowPolylineMeasurementResult:
        return self._feature_measurement(
            request,
            self._gateway.measure_polyline,
            ViewerWindowPolylineMeasurementResult,
        )

    def measure_region(
        self, request: ViewerWindowRegionMeasurementRequest
    ) -> ViewerWindowRegionMeasurementResult:
        return self._feature_measurement(
            request, self._gateway.measure_region, ViewerWindowRegionMeasurementResult
        )

    def _feature_measurement(
        self,
        request: MeasurementRequestT,
        send: Callable[[MeasurementRequestT], Mapping[str, object]],
        result_type: type[MeasurementResultT],
    ) -> MeasurementResultT:
        """Decode the declared DTO once; do not reconstruct pixel/geometry records."""
        try:
            response = send(request)
            if response[ViewerControlResponseField.STATUS.value] != self.SUCCESS_STATUS:
                raise ValueError(response[ViewerControlResponseField.MESSAGE.value])
            result = dataclass_from_mapping(
                result_type,
                {
                    "schema_version": SCHEMA_VERSION,
                    "connection": request.connection,
                    "observed": True,
                    "measurement": response["measurement"],
                    "coordinates": response["coordinates"],
                },
            )
            if (
                result.coordinates.route_key != request.measurement.route_key
                or result.coordinates.axis_indices
                != dict(request.measurement.axis_indices)
            ):
                raise ValueError("Measurement response route/axis identity mismatch.")
            if result.measurement.vertices_yx != request.measurement.vertices_yx:
                raise ValueError("Measurement response native coordinate mismatch.")
            return result
        except _VIEWER_BOUNDARY_ERRORS as error:
            return result_type.from_error(
                connection=request.connection,
                error=AgentError.from_exception(
                    "viewer_feature_measurement_failed", error
                ),
            )

    def apply_intensity_window(
        self,
        request: ViewerWindowIntensityWindowRequest,
    ) -> ViewerWindowIntensityWindowResult:
        try:
            response = self._gateway.apply_intensity_window(request)
        except _VIEWER_GATEWAY_ERRORS as exc:
            return ViewerWindowIntensityWindowResult.from_request_error(
                request=request,
                error=AgentError.from_exception("viewer_intensity_window_failed", exc),
            )

        try:
            reader = ViewerControlResponsePayload(response)
            if reader.status != self.SUCCESS_STATUS:
                return ViewerWindowIntensityWindowResult.from_request_error(
                    request=request,
                    error=AgentError(
                        code="viewer_intensity_window_failed",
                        message=reader.error_message(),
                    ),
                )
            identity_payloads = reader[
                ViewerIntensityWindowField.MATCHED_PAYLOAD_IDENTITIES
            ].required_sequence()
            route_key = (
                reader[ViewerIntensityWindowField.ROUTE_KEY]
                .typed(str)
                .required_scalar("a string")
            )
            axis_indices = reader[
                ViewerIntensityWindowField.AXIS_INDICES
            ].required_axis_indices()
            requested_percentiles = reader[
                ViewerIntensityWindowField.REQUESTED_PERCENTILES
            ].required_numeric_pair()
            resolved_limits = reader[
                ViewerIntensityWindowField.RESOLVED_LIMITS
            ].required_numeric_pair()
            matched_payload_count = reader[
                ViewerIntensityWindowField.MATCHED_PAYLOAD_COUNT
            ].required_nonnegative_count()
            contributing_payload_count = reader[
                ViewerIntensityWindowField.CONTRIBUTING_PAYLOAD_COUNT
            ].required_nonnegative_count()
            contributing_pixel_count = reader[
                ViewerIntensityWindowField.CONTRIBUTING_PIXEL_COUNT
            ].required_nonnegative_count()
            controls = request.intensity_window
            if route_key != controls.route_key:
                raise ValueError("Viewer intensity-window response route mismatch.")
            if axis_indices != dict(controls.axis_indices):
                raise ValueError(
                    "Viewer intensity-window response axis_indices mismatch."
                )
            if requested_percentiles != (
                float(controls.low_percentile),
                float(controls.high_percentile),
            ):
                raise ValueError(
                    "Viewer intensity-window response percentile contract mismatch."
                )
            if not resolved_limits[0] < resolved_limits[1]:
                raise ValueError(
                    "Viewer intensity-window resolved limits must be increasing."
                )
            return ViewerWindowIntensityWindowResult(
                schema_version=SCHEMA_VERSION,
                connection=request.connection,
                applied=True,
                route_key=route_key,
                axis_indices=axis_indices,
                requested_percentiles=requested_percentiles,
                resolved_limits=resolved_limits,
                matched_payload_count=matched_payload_count,
                matched_payload_identities=tuple(
                    ViewerResponsePayload.from_value(
                        payload,
                        entry_label="Viewer intensity payload identities",
                    ).intensity_payload_identity()
                    for payload in identity_payloads
                ),
                contributing_payload_count=contributing_payload_count,
                contributing_pixel_count=contributing_pixel_count,
            ).require_applied_contribution()
        except _VIEWER_RESPONSE_ERRORS as exc:
            return ViewerWindowIntensityWindowResult.from_request_error(
                request=request,
                error=AgentError.from_exception(
                    "viewer_intensity_window_response_invalid", exc
                ),
            )

    def sample_image(
        self,
        request: ViewerWindowImageSampleRequest,
    ) -> ViewerWindowImageSampleResult:
        result = self.window_payloads(request.payload_request())
        raw_image_records = tuple(
            project_dataclass(
                ViewerWindowImageSampleRecord, payload,
                layer_route_key=layer.route_key, layer_title=layer.title,
                payload_route_key=payload.route_key,
            )
            for layer in result.layers
            for payload in ViewerPayloadContent.image_payloads(layer.payloads)
        )
        image_layer_route_keys = tuple(
            dict.fromkeys(
                record.layer_route_key
                for record in raw_image_records
            )
        )
        requested_route_key = request.route_key
        resolved_route_key = request.route_key
        auto_selected_route_key = None
        route_selection_failed = False
        local_errors: list[AgentError] = []
        local_warnings: list[AgentWarning] = []

        auto_selected_route_key, resolved_route_key, route_selection_failed = request.for_request_sample_image(auto_selected_route_key, image_layer_route_keys, local_warnings, local_errors, result, resolved_route_key, route_selection_failed)

        image_records: tuple[ViewerWindowImageSampleRecord, ...]
        if route_selection_failed:
            image_records = ()
        elif resolved_route_key is None:
            image_records = raw_image_records
        else:
            image_records = tuple(
                record
                for record in raw_image_records
                if record.layer_route_key == resolved_route_key
            )
        axis_filter_applied_by_viewer = True
        client_side_axis_filter_applied = False
        if isinstance(request.axis_indices, tuple):
            route_filtered_image_records = image_records
            image_records = tuple(
                record
                for record in route_filtered_image_records
                if record.axis_indices == request.axis_indices
            )
            axis_filter_applied_by_viewer = len(image_records) == len(
                route_filtered_image_records
            )
            client_side_axis_filter_applied = not axis_filter_applied_by_viewer
            if client_side_axis_filter_applied:
                local_warnings.append(
                    AgentWarning(
                        code="viewer_payload_axis_filter_not_applied",
                        message=(
                            "Viewer returned image payload records outside the "
                            "requested axis_indices; MCP filtered them client-side."
                        ),
                        hint=(
                            "The viewer process may be stale. Restart and re-stream "
                            "the viewer if bounded sampling should happen in-process."
                        ),
                    )
                )
        sample_protocol_supported = any(
            record.array_value_summary.protocol_supported for record in image_records
        )
        if image_records and not sample_protocol_supported:
            local_warnings.append(
                AgentWarning(
                    code="viewer_payload_array_sampling_unavailable",
                    message=(
                        "Viewer payload records did not include array_value_summary; "
                        "bounded array sampling was not applied by the viewer."
                    ),
                    hint=(
                        "Restart the viewer process and re-stream the layer so it "
                        "loads the current viewer payload protocol."
                    ),
                )
            )
        matched_image_record_count = len(image_records)
        returned_image_records = image_records[: request.max_records]
        sample_included_count = sum(
            1
            for record in returned_image_records
            if record.array_value_summary.sample_included
        )
        total_record_count = sum(len(layer.payloads) for layer in result.layers)
        raw_image_record_count = len(raw_image_records)
        return ViewerWindowImageSampleResult(
            schema_version=SCHEMA_VERSION,
            observed=result.observed,
            route_key=resolved_route_key,
            requested_route_key=requested_route_key,
            auto_selected_route_key=auto_selected_route_key,
            candidate_image_route_keys=image_layer_route_keys,
            axis_indices=request.axis_indices,
            array_slices=request.array_slices,
            record_count=matched_image_record_count,
            returned_record_count=len(returned_image_records),
            records_truncated_count=(
                matched_image_record_count - len(returned_image_records)
            ),
            total_payload_record_count=total_record_count,
            raw_image_record_count=raw_image_record_count,
            filtered_out_image_record_count=(
                raw_image_record_count - matched_image_record_count
            ),
            non_image_record_count=total_record_count - raw_image_record_count,
            axis_filter_applied_by_viewer=axis_filter_applied_by_viewer,
            client_side_axis_filter_applied=client_side_axis_filter_applied,
            sample_protocol_supported=sample_protocol_supported,
            sample_included_count=sample_included_count,
            sample_omitted_count=(len(returned_image_records) - sample_included_count),
            records=returned_image_records,
            errors=(*result.errors, *local_errors),
            warnings=(*result.warnings, *local_warnings),
        )

    def summarize_rois(
        self,
        request: ViewerWindowRoiSummaryRequest,
    ) -> ViewerWindowRoiSummaryResult:
        result = self.window_payloads(request.payload_request())

        payload_summaries = []
        payload_type_counts: dict[str, int] = {}
        payload_record_count = 0
        total_roi_count = 0
        returned_roi_count = 0
        total_roi_member_count = 0
        returned_roi_member_count = 0
        roi_count_exact = True
        for layer in result.layers:
            for payload in layer.payloads:
                payload_record_count += 1
                payload_type_counts[payload.data_type] = (
                    payload_type_counts.get(payload.data_type, 0) + 1
                )
                for roi_payload in payload.roi_payload_records:
                    shape_payload_count = roi_payload.summary.returned_member_count(
                        len(roi_payload.shape_payloads)
                    )
                    returned_shape_payload_count = len(roi_payload.shape_payloads)
                    payload_truncated = returned_shape_payload_count < shape_payload_count
                    semantic_payloads = self._semantic_shape_payloads(
                        roi_payload.shape_payloads
                    )
                    total_roi_count += len(semantic_payloads)
                    returned_roi_count += len(semantic_payloads)
                    total_roi_member_count += shape_payload_count
                    returned_roi_member_count += returned_shape_payload_count
                    roi_count_exact = roi_count_exact and not payload_truncated
                    duplicate_member_count = (
                        max(0, shape_payload_count - len(semantic_payloads))
                        if not payload_truncated
                        else max(0, returned_shape_payload_count - len(semantic_payloads))
                    )
                    areas = self._numeric_metadata(semantic_payloads, "area")
                    perimeters = self._numeric_metadata(semantic_payloads, "perimeter")
                    payload_summaries.append(
                        ViewerWindowRoiPayloadSummary(
                            layer_route_key=layer.route_key,
                            layer_title=layer.title,
                            payload_route_key=roi_payload.route_key,
                            path=roi_payload.path,
                            components=roi_payload.components,
                            axis_indices=roi_payload.axis_indices,
                            roi_count=len(semantic_payloads),
                            returned_roi_count=len(semantic_payloads),
                            roi_count_exact=not payload_truncated,
                            roi_member_count=shape_payload_count,
                            returned_roi_member_count=returned_shape_payload_count,
                            roi_duplicate_member_count=duplicate_member_count,
                            roi_payloads_truncated=payload_truncated,
                            area=self._numeric_stats(areas),
                            perimeter=self._numeric_stats(perimeters),
                            bounds_yx=roi_payload.summary.optional(roi_payload.summary.shape_coordinate_bounds_yx),
                            coordinate_count=roi_payload.summary.optional(roi_payload.summary.shape_coordinate_count),
                            spatial_origin_yx=roi_payload.summary.source_domain.origin_yx,
                            source_spatial_shape_yx=roi_payload.summary.source_domain.source_shape_yx,
                            out_of_source_bounds_count=roi_payload.summary.optional(roi_payload.summary.shape_out_of_source_bounds_count),
                            example_rois=tuple(
                                self._example_roi(shape_payload)
                                for shape_payload in semantic_payloads[
                                    : request.max_examples
                                ]
                            ),
                        )
                    )

        return ViewerWindowRoiSummaryResult(
            schema_version=SCHEMA_VERSION,
            observed=result.observed,
            route_key=request.route_key,
            axis_indices=request.axis_indices,
            layer_count=result.layer_count,
            payload_record_count=payload_record_count,
            payload_type_counts=payload_type_counts,
            roi_payload_count=len(payload_summaries),
            total_roi_count=total_roi_count,
            returned_roi_count=returned_roi_count,
            roi_count_exact=roi_count_exact,
            total_roi_member_count=total_roi_member_count,
            returned_roi_member_count=returned_roi_member_count,
            roi_payloads_truncated=not roi_count_exact,
            payloads=tuple(payload_summaries),
            errors=result.errors,
            warnings=result.warnings,
        )

    @staticmethod
    def _numeric_metadata(
        shape_payloads: tuple[Mapping[str, JsonValue], ...],
        field_name: str,
    ) -> tuple[float, ...]:
        values: list[float] = []
        for shape_payload in shape_payloads:
            metadata = shape_payload.get("metadata")
            if not isinstance(metadata, Mapping):
                continue
            value = metadata.get(field_name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
        return tuple(values)

    @staticmethod
    def _semantic_shape_payloads(
        shape_payloads: tuple[Mapping[str, JsonValue], ...],
    ) -> tuple[Mapping[str, JsonValue], ...]:
        unique: dict[object, Mapping[str, JsonValue]] = {}
        for shape_payload in shape_payloads:
            metadata = shape_payload.get("metadata")
            if isinstance(metadata, Mapping) and metadata:
                identity = semantic_roi_identity_from_metadata(metadata)
            else:
                identity = repr(sorted(shape_payload.items(), key=repr))
            unique.setdefault(identity, shape_payload)
        return tuple(unique.values())

    @staticmethod
    def _numeric_stats(values: tuple[float, ...]) -> ViewerWindowRoiNumericStatistics | None:
        if not values:
            return None
        ordered = sorted(values)
        return ViewerWindowRoiNumericStatistics(
            min=ordered[0], median=ordered[len(ordered) // 2],
            mean=sum(ordered) / len(ordered), max=ordered[-1],
        )

    @staticmethod
    def _example_roi(shape_payload: Mapping[str, JsonValue]) -> ViewerWindowRoiExample:
        metadata = shape_payload.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        decoded_metadata = _ViewerWindowRoiMetadata.from_mapping(metadata)
        return ViewerWindowRoiExample(
            type=shape_payload.get("type"), label=decoded_metadata.label,
            area=decoded_metadata.area, centroid_yx=decoded_metadata.centroid,
            bbox_yxyx=decoded_metadata.bbox, perimeter=decoded_metadata.perimeter,
            source_spatial_shape_yx=decoded_metadata.source_spatial_shape_yx,
        )

    def validation_summary(
        self,
        request: ViewerWindowValidationRequest,
    ) -> ViewerWindowValidationSummaryResult:
        connection = request.connection
        state = self.window_state(
            ViewerWindowStateRequest(
                connection=connection,
                timeout_ms=request.timeout_ms,
                state_controls=request.state_controls,
                include_response=False,
            )
        )
        return ViewerWindowValidationAuthority.validation_summary(
            connection=connection,
            request=request,
            state=state,
        )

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
            missing_routes = (
                reader[ViewerLayerIsolationField.MISSING_ROUTE_KEYS]
                .typed(str)
                .required_tuple()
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
                applied=reader[ViewerLayerIsolationField.APPLIED]
                .typed(bool)
                .required_scalar("a boolean"),
                selected_route_key=request.isolation.selected_route,
                visible_route_keys=tuple(
                    layer.route_key for layer in mounted_layers if layer.visible
                ),
                hidden_route_keys=tuple(
                    layer.route_key for layer in mounted_layers if not layer.visible
                ),
                missing_route_keys=missing_routes,
                changed_route_count=reader[
                    ViewerLayerIsolationField.CHANGED_ROUTE_COUNT
                ]
                .typed(int)
                .required_scalar("an integer"),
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

    def _snapshot_result_from_response(
        self,
        *,
        connection: ExecutionConnectionSpec,
        request: ViewerWindowSnapshotRequest,
        response: JsonObject,
    ) -> ViewerWindowSnapshotResult:
        reader = ViewerControlResponsePayload(response)
        observation = reader["observation"].typed(WindowVisualObservation).optional()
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
        viewer = reader[ViewerControlField.VIEWER].required_child().viewer_descriptor()
        resource_payload = reader[ViewerControlField.RESOURCE].required_mapping()
        return ViewerWindowSnapshotResult(
            schema_version=SCHEMA_VERSION,
            connection=connection,
            **request.capture_fields(),
            captured=True,
            observation=observation,
            resource=dataclass_from_mapping(AgentResourceRef, resource_payload),
            viewer=viewer,
            width=reader[ViewerControlField.WIDTH].typed(int).optional(),
            height=reader[ViewerControlField.HEIGHT].typed(int).optional(),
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
                    reader[ViewerControlField.NATIVE_VIEWPORT].required_mapping()
                )
            ),
            native_dimensions=dataclass_from_mapping(
                ViewerNativeDimensions,
                reader[ViewerControlField.NATIVE_DIMENSIONS].required_mapping(),
            ),
            active_dimension_label_route=reader[
                ViewerControlField.ACTIVE_DIMENSION_LABEL_ROUTE
            ]
            .typed(str)
            .optional(),
            viewer_ndim=reader[ViewerControlField.VIEWER_NDIM]
            .typed(int)
            .required_scalar("an integer"),
            current_step=reader[ViewerControlField.CURRENT_STEP]
            .typed(int)
            .required_tuple(),
            axis_labels=reader[ViewerControlField.AXIS_LABELS]
            .typed(str)
            .required_tuple(),
            component_group_count=reader[ViewerControlField.COMPONENT_GROUP_COUNT]
            .typed(int)
            .required_scalar("an integer"),
            component_item_count=reader[ViewerControlField.COMPONENT_ITEM_COUNT]
            .typed(int)
            .required_scalar("an integer"),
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
