"""Command declaration framework for the MCP dev client."""

from __future__ import annotations

import argparse
import json
import sys
from abc import abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import ClassVar

from arraypipe.mcp.dev_client_command_base import (
    McpDevCommandSpec,
    SingleToolCommandSpec,
)

from formbridge.contracts import AgentCliRequest
from python_introspect import JsonValue

from arraypipe.mcp.dev_client_call_models import McpDevToolCall
from arraypipe.mcp.dev_client_cli_models import (
    ViewerConnectionArguments,
    add_ui_connection_options,
    add_viewer_connection_options,
    add_viewer_port_argument,
)
from arraypipe.mcp.dev_client_cli_options import (
    McpToolArguments,
    ui_request_tool_arguments,
)
from arraypipe.mcp.dev_client_models import McpDevToolListResponse
from arraypipe.mcp.dev_client_rendering import ToolListRenderer
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import list_mcp_session_tools
from arraypipe.mcp.dev_client_wire_models import (
    McpDevClientPhase,
    McpDevServerSpec,
)


class StdinSourceCommandSpec(McpDevCommandSpec):
    """Independent source-input capability composed with execution/rendering."""

    def prepare_input(
        self,
        args: argparse.Namespace,
        *,
        stdin_context: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        super().prepare_input(args, stdin_context=stdin_context)
        if args.source_file == "-":
            with stdin_context():
                args.source_text = sys.stdin.read()
            args.source_file = None


class SessionOnlyCommandSpec(McpDevCommandSpec):
    """Command executed directly against the MCP session without prebuilt tool calls."""

    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        del args
        return ()


class ToolsCommandSpec(SessionOnlyCommandSpec):
    command = "tools"
    help = "List current-source MCP tools."
    execution_phase = McpDevClientPhase.LIST_TOOLS

    json_help = (
        "Render structured MCP JSON, preserving full metadata for entries "
        "selected by --contains and --limit."
    )

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--contains")
        parser.add_argument("--limit", type=int, default=80)
        parser.add_argument(
            "--flat",
            action="store_true",
            help="Render a flat tool list instead of grouping by capability declarations.",
        )

    async def _execute_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        timeout_seconds: float,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolListResponse:
        del args, prepared_calls
        return await list_mcp_session_tools(
            session,
            timeout_seconds=timeout_seconds,
        )

    def transport_failure_response(
        self,
        server_spec: McpDevServerSpec,
        phase: McpDevClientPhase,
        exception: BaseException,
        *,
        server_stderr_tail: str | None,
    ) -> McpDevToolListResponse:
        return McpDevToolListResponse.from_transport_failure(
            server_spec,
            phase,
            exception,
            server_stderr_tail=server_stderr_tail,
        )

    def render_result(self, response, args: argparse.Namespace) -> str:
        if args.json:
            return json.dumps(
                ToolListRenderer.project_response(
                    response, contains=args.contains, limit=args.limit
                ),
                indent=2,
                sort_keys=True,
            )
        return ToolListRenderer.render(
            response,
            contains=args.contains,
            limit=args.limit,
            grouped=not args.flat,
        )


class RequestCommandSpec(SingleToolCommandSpec):
    """Single-tool command projecting CLI args onto a typed AgentCliRequest."""

    @abstractmethod
    def build_request(self, args: argparse.Namespace) -> AgentCliRequest:
        """Build the typed request DTO for this command."""

    def tool_arguments_for_request(
        self,
        args: argparse.Namespace,
        request: AgentCliRequest,
    ) -> dict[str, JsonValue]:
        del args
        return McpToolArguments.from_payload(request.as_tool_arguments())

    def tool_arguments(self, args: argparse.Namespace) -> dict[str, JsonValue]:
        return self.tool_arguments_for_request(args, self.build_request(args))


class UiRequestCommandSpec(RequestCommandSpec):
    """Single-tool command projecting CLI args onto a request + UI connection envelope."""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_request_parser(parser)
        add_ui_connection_options(parser)

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific CLI arguments before UI connection options."""

    def tool_arguments_for_request(
        self,
        args: argparse.Namespace,
        request: AgentCliRequest,
    ) -> dict[str, JsonValue]:
        return ui_request_tool_arguments(
            args,
            request,
            timeout_ms=args.timeout_ms,
        )


class ViewerRequestCommandSpec(RequestCommandSpec):
    """Single-tool command projecting CLI args onto a viewer connection + request DTO."""

    allow_positional_value_after_port_option: ClassVar[bool] = False

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        add_viewer_port_argument(parser)
        self.configure_viewer_parser(parser)
        add_viewer_connection_options(parser)

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific CLI arguments between viewer port and connection options."""

    @abstractmethod
    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> AgentCliRequest:
        """Build the typed viewer request DTO from parsed args and viewer connection."""

    def build_request(self, args: argparse.Namespace) -> AgentCliRequest:
        connection = ViewerConnectionArguments.from_args(
            args,
            allow_positional_value_after_port_option=(
                self.allow_positional_value_after_port_option
            ),
        )
        return self.build_viewer_request(args, connection)


class UiBridgeCommandSpec(McpDevCommandSpec):
    """Command specification that accepts live UI bridge connection options."""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        add_ui_connection_options(parser)
