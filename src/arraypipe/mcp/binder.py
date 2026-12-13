"""Generic MCP capability binder combining UI-bridge and viewer connection parameters."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import Parameter

from formbridge.bridge.transport import UiBridgeConnectionSpec

from arraypipe.agent.ui_connection import UiBridgeCapabilityMcpBinder
from arraypipe.agent.viewer_capabilities import ViewerCapabilityMcpBinder
from arraypipe.mcp.server import McpCapabilityBinder
from arraypipe.mcp.server_connection_args import (
    McpUiBridgeConnectionRequest,
    McpViewerConnectionToolArgs,
    McpViewerConnectionToolFields,
    UiBridgeConnectionToolArgs,
)
from arraypipe.mcp.viewer_timeout import McpViewerTimeoutPolicy
from arraypipe.util.jsonable import JsonValue


class ApplicationMcpCapabilityBinder(
    McpCapabilityBinder,
    UiBridgeCapabilityMcpBinder,
    ViewerCapabilityMcpBinder,
):
    """MCP binder with UI-bridge and viewer connection parameters."""

    @staticmethod
    def ui_connection_parameter() -> Parameter:
        return Parameter(
            "connection",
            Parameter.KEYWORD_ONLY,
            default=None,
            annotation=McpUiBridgeConnectionRequest | None,
        )

    def ui_connection(
        self, arguments: Mapping[str, JsonValue]
    ) -> UiBridgeConnectionSpec:
        connection = arguments["connection"]
        tool_args = (
            UiBridgeConnectionToolArgs.default()
            if connection is None
            else UiBridgeConnectionToolArgs.from_request(connection)
        )
        return tool_args.resolve(self.context)

    @staticmethod
    def viewer_connection_parameters() -> tuple[Parameter, ...]:
        return McpViewerConnectionToolFields.signature_parameters(
            McpViewerTimeoutPolicy
        )

    @staticmethod
    def viewer_control(
        arguments: Mapping[str, JsonValue],
    ) -> McpViewerConnectionToolArgs:
        return McpViewerConnectionToolFields.from_tool_arguments(
            arguments
        ).to_control_args(McpViewerTimeoutPolicy)
