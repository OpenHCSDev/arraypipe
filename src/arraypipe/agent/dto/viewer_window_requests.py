from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self, cast

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.execution_connection import (
    ExecutionConnectionFields,
    ExecutionConnectionSpec,
)
from arraypipe.agent.dto.viewer import (
    ViewerWindowComponentCountsMixin,
    ViewerWindowImageColorResult,
    ViewerWindowNativePresentationResult,
    ViewerWindowPresentationRequest,
    ViewerWindowStateResult,
    ViewerWindowViewportResult,
)
from arraypipe.agent.dto.viewer_window_control_request import (
    VIEWER_WINDOW_CONTROL_TIMEOUT_MS_DEFAULT,
    ViewerWindowControlRequest,
)
from arraypipe.runtime.viewer.viewer_control_options import ViewerPayloadControlOptions
from arraypipe.runtime.viewer.viewer_control_protocol import ApplicationViewerControlMessageType
from arraypipe.runtime.viewer.viewer_controls import ViewerPayloadProjectionOptions
from arraypipe.runtime.viewer.viewer_navigation_controls import (
    ViewerLayerIsolationControlOptions,
    ViewerNavigationControlOptions,
)
from arraypipe.runtime.viewer.viewer_protocol import (
    ViewerControlMessageType,
    ViewerImageColorControlOptions,
    ViewerNativeWindowControlOptions,
)
from python_introspect import JsonValue, to_jsonable
from zmqruntime.viewer_protocol import ViewerNativeViewportPresentation

from formbridge.contracts import (
    AGENT_REQUEST_FACTORY_FLATTENED_DEFAULTS_METADATA_KEY,
    AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY,
    AgentError,
    AgentResultEnvelope,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowPayloadRequest(ViewerWindowControlRequest):
    payload_projection: ViewerPayloadProjectionOptions = field(
        default_factory=ViewerPayloadProjectionOptions
    )

    @classmethod
    def for_control_request(
        cls,
        request: ViewerWindowControlRequest,
        *,
        payload_projection: ViewerPayloadProjectionOptions,
        include_response: bool = False,
    ) -> ViewerWindowPayloadRequest:
        return cls(
            connection=request.connection,
            timeout_ms=request.timeout_ms,
            include_response=include_response,
            payload_projection=payload_projection,
        )

    @staticmethod
    def array_slices_from_fields(
        value: tuple[tuple[int, int], ...] | list[tuple[int, int]] | list[list[int]],
    ) -> tuple[tuple[int, int], ...]:
        return tuple((start, stop) for start, stop in value)

    @classmethod
    def from_fields(
        cls,
        *,
        connection: ExecutionConnectionSpec,
        timeout_ms: int = VIEWER_WINDOW_CONTROL_TIMEOUT_MS_DEFAULT,
        route_key: str | None = None,
        axis_indices: tuple[int, ...] | list[int] | dict[str, int] | None = None,
        include_array_values: bool | None = None,
        max_array_elements: int | None = None,
        array_slices: (
            tuple[tuple[int, int], ...] | list[tuple[int, int]] | list[list[int]] | None
        ) = None,
        include_shape_payloads: bool | None = None,
        max_shape_payloads: int | None = None,
        include_response: bool = False,
    ) -> Self:
        return cls(
            connection=connection,
            timeout_ms=timeout_ms,
            include_response=include_response,
            payload_projection=ViewerPayloadProjectionOptions(
                controls=ViewerPayloadControlOptions.from_overrides(
                    route_key=route_key,
                    axis_indices=cls.axis_indices_from_fields(axis_indices),
                    include_array_values=include_array_values,
                    max_array_elements=max_array_elements,
                    array_slices=(
                        None
                        if array_slices is None
                        else cls.array_slices_from_fields(array_slices)
                    ),
                    include_shape_payloads=include_shape_payloads,
                    max_shape_payloads=max_shape_payloads,
                )
            ),
        )

    def option_tool_arguments(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {}
        payload.update(
            cast(
                dict[str, JsonValue],
                to_jsonable(self.payload_projection.controls),
            )
        )
        payload["include_response"] = self.include_response
        return payload


class ControlPayloadViewerWindowPresentationRequest(ViewerWindowPresentationRequest):
    """Shared control_payload override beneath ViewerWindowPresentationRequest."""

    @property
    def control_payload(self):
        return self.presentation


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowViewportRequest(ControlPayloadViewerWindowPresentationRequest):
    """Apply native 2D camera properties without changing layer or pixel state."""

    presentation: ViewerNativeViewportPresentation
    message_type = ViewerControlMessageType.VIEWPORT.value

    @property
    def result_type(self):
        return ViewerWindowViewportResult


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowImageColorRequest(ViewerWindowPresentationRequest):
    color: ViewerImageColorControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )
    message_type = ApplicationViewerControlMessageType.IMAGE_COLOR.value

    @property
    def result_type(self):
        return ViewerWindowImageColorResult

    @property
    def control_payload(self):
        return self.color


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowNativePresentationRequest(
    ControlPayloadViewerWindowPresentationRequest,
):
    presentation: ViewerNativeWindowControlOptions
    message_type = ApplicationViewerControlMessageType.WINDOW_PRESENTATION.value

    @property
    def result_type(self):
        return ViewerWindowNativePresentationResult


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowNavigationRequest(ViewerWindowControlRequest):
    navigation: ViewerNavigationControlOptions = field(
        metadata={
            AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True,
            AGENT_REQUEST_FACTORY_FLATTENED_DEFAULTS_METADATA_KEY: {
                "visible": True,
                "selected": True,
            },
        },
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowLayerIsolationRequest(ViewerWindowControlRequest):
    isolation: ViewerLayerIsolationControlOptions = field(
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )


@dataclass(frozen=True, slots=True)
class ViewerWindowProbeResult(
    ViewerWindowComponentCountsMixin,
    AgentResultEnvelope,
    ExecutionConnectionFields,
):
    reachable: bool


def viewer_window_probe_from_state(
    state: ViewerWindowStateResult,
) -> ViewerWindowProbeResult:
    return ViewerWindowProbeResult(
        schema_version=SCHEMA_VERSION,
        connection=state.connection,
        reachable=state.observed,
        observed=state.observed,
        viewer=state.viewer,
        layer_count=state.layer_count,
        component_group_count=state.component_group_count,
        component_item_count=state.component_item_count,
        errors=state.errors,
        warnings=state.warnings,
    )


@dataclass(frozen=True, slots=True)
class ViewerEndpointDiscoveryResult:
    """One viewer-endpoint sweep's classification."""

    schema_version: str
    endpoints: tuple[dict[str, JsonValue], ...] = ()
    errors: tuple[AgentError, ...] = ()
