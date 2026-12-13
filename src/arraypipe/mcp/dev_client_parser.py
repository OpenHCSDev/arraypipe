"""Argument parser construction for the MCP dev client CLI."""

from __future__ import annotations

import argparse
import sys

from arraypipe.agent.capability_declarations import (
    FullLocalCapabilitySurfaceProfile,
    LocalCapabilitySurfaceProfile,
)
from arraypipe.application import Application, ApplicationNotActive
from arraypipe.mcp.dev_client_command_base import McpDevCommandSpec
from arraypipe.mcp.dev_client_wire_models import DEFAULT_CALL_TIMEOUT_SECONDS


def _active_application_labels() -> tuple[str, str]:
    try:
        application = Application.active()
    except ApplicationNotActive:
        return ("ArrayPipe", "arraypipe.mcp")
    return (application.display_name, application.mcp_module())


def _build_parser() -> argparse.ArgumentParser:
    display_name, mcp_module = _active_application_labels()
    root_options = argparse.ArgumentParser(add_help=False)
    _add_common_options(
        root_options,
        suppress_defaults=False,
        display_name=display_name,
        mcp_module=mcp_module,
    )
    command_options = argparse.ArgumentParser(
        add_help=False,
        argument_default=argparse.SUPPRESS,
    )
    _add_common_options(
        command_options,
        suppress_defaults=True,
        display_name=display_name,
        mcp_module=mcp_module,
    )

    parser = argparse.ArgumentParser(
        description=(
            f"Launch a fresh {display_name} MCP stdio server from this checkout and "
            "call development tools without relying on MCP client process reuse."
        ),
        parents=[root_options],
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    for command_spec in McpDevCommandSpec.all_specs():
        command_spec.register_parser(subparsers, command_options)
    shell_parser = subparsers.add_parser(
        _SHELL_COMMAND_NAME,
        aliases=_SHELL_COMMAND_ALIASES,
        help="Run multiple dev-client commands through one persistent MCP session.",
        parents=[command_options],
    )
    shell_parser.set_defaults(command=_SHELL_COMMAND_NAME)
    shell_parser.add_argument(
        "--command",
        dest="command_lines",
        action="append",
        help="Execute one command line; repeat for a non-interactive batch.",
    )
    shell_parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the session after the first usage, transport, or tool error.",
    )
    shell_parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Do not print the interactive shell prompt.",
    )
    return parser


def _add_common_options(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool,
    display_name: str,
    mcp_module: str,
) -> None:
    def _default(value: object) -> dict[str, object]:
        return {} if suppress_defaults else {"default": value}

    parser.add_argument(
        "--python",
        help=f"Python executable used to launch `-m {mcp_module}`.",
        **_default(sys.executable),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        help="Client-side timeout for initialize, list, and each tool call.",
        **_default(DEFAULT_CALL_TIMEOUT_SECONDS),
    )
    parser.add_argument(
        "--allow-error-payloads",
        action="store_true",
        help=f"Exit zero even when a tool returns MCP or {display_name} agent errors.",
        **_default(False),
    )
    parser.add_argument(
        "--surface",
        choices=LocalCapabilitySurfaceProfile.names(),
        help="MCP capability surface used by the fresh server.",
        **_default(FullLocalCapabilitySurfaceProfile.name),
    )
    parser.add_argument(
        "--resident",
        dest="resident_server",
        action=argparse.BooleanOptionalAction,
        help=(
            "Reuse a resident MCP server over a unix socket across "
            "command invocations. --no-resident uses a fresh stdio "
            "server per command."
        ),
        **_default(True),
    )


_SHELL_COMMAND_NAME = "shell"


_SHELL_COMMAND_ALIASES = ("session", "batch")
