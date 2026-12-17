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
from arraypipe.mcp.dev_client_cli_options import ui_request_tool_arguments, from_payload
from arraypipe.mcp.dev_client_models import McpDevToolListResponse
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import list_mcp_session_tools
from arraypipe.mcp.dev_client_wire_models import (
    McpDevClientPhase,
    McpDevServerSpec,
)
from arraypipe.agent.capability_declarations import AgentCapabilityDeclaration
from typing import Any
from arraypipe.agent.capability_exposition import CapabilityWorkflowGroup
from arraypipe.mcp.dev_client_render_options import CatalogRenderOptions
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from arraypipe.mcp.dev_client_rendering import diagnostic_lines
from arraypipe.agent.capabilities import get_agent_capability
from dataclasses import replace
from python_introspect import to_jsonable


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
                tool_list_renderer_project_response(response, contains=args.contains, limit=args.limit),
                indent=2,
                sort_keys=True,
            )
        return tool_list_renderer_render(response, 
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
        return from_payload(request.as_tool_arguments())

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
    request_type: ClassVar[type[AgentCliRequest] | None] = None

    def request_factory(self) -> Callable[..., AgentCliRequest]:
        if self.request_type is None:
            raise TypeError(f"{type(self).__name__} must define request_type or build_viewer_request.")
        return self.request_type.from_fields

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        add_viewer_port_argument(parser)
        self.configure_viewer_parser(parser)
        add_viewer_connection_options(parser)

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific CLI arguments between viewer port and connection options."""

    @staticmethod
    def add_route_key_arguments(
        parser: argparse.ArgumentParser,
        *,
        option_help: str,
        positional_help: str | None = None,
    ) -> None:
        """Add optional positional ``route_key`` plus ``--route-key`` alias."""
        parser.add_argument("route_key", nargs="?", help=positional_help)
        parser.add_argument(
            "--route-key",
            dest="route_key_option",
            help=option_help,
        )

    @staticmethod
    def add_axis_index_arguments(
        parser: argparse.ArgumentParser,
        *,
        include_axis_indices: bool = False,
        help: str = "Route-local semantic payload axis index; repeat for multiple axes.",
    ) -> None:
        """Add repeatable ``--axis-index`` (and optional ``--axis-indices``)."""
        if include_axis_indices:
            parser.add_argument("--axis-indices")
            parser.add_argument(
                "--axis-index",
                action="append",
                default=[],
                metavar="NAME=INDEX",
                help=help,
            )
            return
        parser.add_argument(
            "--axis-index",
            action="append",
            metavar="NAME=INDEX",
            help=help,
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        """Return request-specific keyword arguments beyond connection and timeout."""
        raise NotImplementedError

    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> AgentCliRequest:
        """Build the typed viewer request DTO from parsed args and viewer connection."""
        return self.request_factory()(
            connection=connection.execution_connection,
            timeout_ms=connection.window_control_timeout_ms,
            **self.viewer_request_kwargs(args),
        )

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


def tool_list_renderer_selected_tools(response: Any, *, contains: str | None, limit: int):
    return CatalogRenderOptions(contains=contains, limit=limit).select(
        response.tools,
        lambda tool: f"{tool.name} {tool.description or ''}",
    )


def tool_list_renderer_project_response(response: Any, *, contains: str | None, limit: int):
    """The JSON view keeps full metadata for the selected tools only."""
    matched, visible = tool_list_renderer_selected_tools(response, contains=contains, limit=limit)
    projected = to_jsonable(replace(response, tools=visible))
    if not isinstance(projected, dict):
        raise TypeError(
            f"Expected serialized tool list response mapping; received {type(projected).__name__}."
        )
    projected.update(
        {
            "matched_tool_count": len(matched),
            "returned_tool_count": len(visible),
            "truncated_tool_count": len(matched) - len(visible),
            "filter": {"contains": contains, "limit": max(limit, 0)},
        }
    )
    return projected


def tool_list_renderer_render(response: Any, *, contains: str | None = None, limit: int = 80, grouped: bool = True) -> str:
    if response.errors:
        return "\n".join(("Tools: failed", *diagnostic_lines(response.errors)))
    tools, visible_tools = tool_list_renderer_selected_tools(response, contains=contains, limit=limit)
    lines = [
        f"Tools: matched={len(tools)} total={response.tool_count} "
        f"shown={len(visible_tools)}"
    ]
    if contains:
        lines.append(f"Filter: contains={contains}")
    if visible_tools:
        lines.append("Tool names:")
        lines.extend(
            _tool_list_renderer_grouped_tool_lines(visible_tools)
            if grouped
            else _tool_list_renderer_tool_lines(visible_tools)
        )
    if len(visible_tools) < len(tools):
        lines.append(f"...<truncated {len(tools) - len(visible_tools)} tools>")
    return "\n".join(lines)


def _tool_list_renderer_tool_lines(tools) -> list[str]:
    return [
        f"- {tool.name}: {McpDevOutputRenderer.text(tool.description)}"
        for tool in tools
    ]


def _tool_list_renderer_grouped_tool_lines(tools) -> list[str]:
    entries = tuple((tool, _tool_list_renderer_capability_for_tool(tool.name)) for tool in tools)
    lines: list[str] = []
    for workflow_group in CapabilityWorkflowGroup:
        group_tools = tuple(
            tool
            for tool, capability in entries
            if capability is not None
            and capability.exposition.workflow_group is workflow_group
        )
        if group_tools:
            lines.append(f"[{workflow_group.title}]")
            lines.extend(_tool_list_renderer_tool_lines(group_tools))
    ungrouped_tools = tuple(
        tool for tool, capability in entries if capability is None
    )
    if ungrouped_tools:
        lines.append("[Ungrouped]")
        lines.extend(_tool_list_renderer_tool_lines(ungrouped_tools))
    return lines


def _tool_list_renderer_capability_for_tool(tool_name: str) -> type[AgentCapabilityDeclaration] | None:
    try:
        return get_agent_capability(tool_name)
    except KeyError:
        return None
