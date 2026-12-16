"""Fail-soft bootstrap for an arraypipe application MCP stdio/socket process."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import logging
import os
from io import TextIOWrapper
from pathlib import Path
from typing import cast, TypedDict

import anyio
from arraypipe.application import Application
from mcp.server.fastmcp import FastMCP
from mcp.server.stdio import stdio_server


def _active_app() -> type[Application]:
    return cast(type[Application], Application.active())
from arraypipe.agent.capabilities import DesktopLocalCapabilitySurfaceProfile
from arraypipe.agent.capability_declarations import LocalCapabilitySurfaceProfile
from arraypipe.agent.capability_transport import ToolName
from arraypipe.util.diagnostics import ExceptionDiagnosticFields
from arraypipe.mcp.execution import McpMainThreadDispatcher, McpTransportExecutor
from arraypipe.mcp.socket import (
    MCP_SOCKET_IDLE_EXIT_SECONDS_DEFAULT,
    McpSocketTransport,
    mcp_dev_socket_path,
)


class McpStdioTransport:
    """Reserve protocol channels and isolate application standard I/O.

    MCP stdio assigns stdout exclusively to JSON-RPC. Libraries imported by an
    application capability may write through either ``sys.stdout`` or file
    descriptor 1, including from background work that outlives the initiating
    call. The transport therefore owns the process channel for its entire
    lifetime rather than asking individual services to redirect output.

    Application stdin is empty. In particular, native runtimes initializing
    after the handshake can inspect descriptor 0 without contending with the
    protocol reader's pending pipe read on Windows.
    """

    def __init__(
        self,
        protocol_stdin: TextIOWrapper,
        protocol_stdout: TextIOWrapper,
    ) -> None:
        self._protocol_stdin = protocol_stdin
        self._protocol_stdout = protocol_stdout
        self.execution = McpTransportExecutor()

    @classmethod
    @contextmanager
    def reserve_process_stdio(cls) -> Iterator[McpStdioTransport]:
        """Reserve the protocol descriptors before server construction."""

        process_stdin = sys.stdin
        process_stdout = sys.stdout
        stdin_fd = process_stdin.fileno()
        stdout_fd = process_stdout.fileno()
        stderr_fd = sys.stderr.fileno()
        process_stdout.flush()
        sys.stderr.flush()

        with (
            os.fdopen(os.dup(stdin_fd), "rb", buffering=0) as protocol_input,
            os.fdopen(os.dup(stdout_fd), "wb", buffering=0) as protocol_output,
            open(os.devnull, "r", encoding="utf-8") as application_stdin,
            TextIOWrapper(
                protocol_input,
                encoding="utf-8",
                errors="replace",
            ) as protocol_stdin,
            TextIOWrapper(
                protocol_output,
                encoding="utf-8",
                errors="strict",
                write_through=True,
            ) as protocol_stdout,
        ):
            try:
                os.dup2(application_stdin.fileno(), stdin_fd)
                os.dup2(stderr_fd, stdout_fd)
                sys.stdin = application_stdin
                sys.stdout = sys.stderr
                transport = cls(protocol_stdin, protocol_stdout)
                try:
                    yield transport
                finally:
                    transport.execution.close()
            finally:
                try:
                    sys.stdout.flush()
                    protocol_stdout.flush()
                finally:
                    sys.stdin = process_stdin
                    sys.stdout = process_stdout
                    try:
                        os.dup2(protocol_stdin.fileno(), stdin_fd)
                    finally:
                        os.dup2(protocol_stdout.fileno(), stdout_fd)

    def run(self, server: FastMCP) -> None:
        """Run one FastMCP server against the reserved protocol channel."""

        self.execution.run(self._run, server)

    async def _run(self, server: FastMCP) -> None:
        async_stdin = anyio.wrap_file(self._protocol_stdin)
        async_stdout = anyio.wrap_file(self._protocol_stdout)
        async with stdio_server(stdin=async_stdin, stdout=async_stdout) as (
            read_stream,
            write_stream,
        ):
            await server._mcp_server.run(
                read_stream,
                write_stream,
                server._mcp_server.create_initialization_options(),
            )


def mcp_local_surface_environment_variable() -> str:
    return _active_app().environment_variable("MCP_LOCAL_SURFACE")


def mcp_verbose_environment_variable() -> str:
    return _active_app().environment_variable("MCP_VERBOSE")


def mcp_stable_launch_command_environment_variable() -> str:
    return _active_app().mcp_stable_launch_command_variable()


def mcp_installation_pointer_environment_variable() -> str:
    return _active_app().mcp_installation_pointer_variable()


def mcp_bootstrap_schema_version() -> str:
    return f"{_active_app().name}.mcp.bootstrap.v1"


def mcp_bootstrap_failure_hint() -> str:
    return (
        f"The {_active_app().display_name} MCP process started, but the full agent server "
        "could not be constructed or run. Fix the startup exception and restart the MCP client."
    )


def mcp_bootstrap_server_instructions() -> str:
    app = _active_app()
    return (
        f"{app.display_name} could not construct its full MCP server. Call "
        f"{ToolName('health_check').qualified(app)} or {ToolName('bootstrap_failure').qualified(app)} "
        "for the structured startup error, fix the local installation, and restart this stdio process."
    )


class McpBootstrapFailurePhase(str, Enum):
    BUILD_SERVER = "build_server"
    RUN_SERVER = "run_server"


class McpBootstrapFailurePayloadWire(TypedDict):
    """FastMCP-compatible wire schema for bootstrap failure payloads."""

    schema_version: str
    ok: bool
    status: str
    service: str
    phase: str
    exception_type: str
    message: str
    hint: str


class McpBootstrapFailurePayloadAuthority:
    """Authoritative projection for MCP bootstrap failure payloads."""

    @staticmethod
    def as_wire(failure: McpBootstrapFailure) -> McpBootstrapFailurePayloadWire:
        return McpBootstrapFailurePayloadWire(
            schema_version=mcp_bootstrap_schema_version(),
            ok=False,
            status="unavailable",
            service=f"{_active_app().name}.mcp",
            phase=failure.phase.value,
            exception_type=failure.exception_type,
            message=failure.message,
            hint=mcp_bootstrap_failure_hint(),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class McpBootstrapFailure(ExceptionDiagnosticFields):
    """Structured startup failure exposed over MCP instead of closing stdio."""

    phase: McpBootstrapFailurePhase

    @classmethod
    def for_bootstrap_phase(
        cls,
        exception: BaseException,
        phase: McpBootstrapFailurePhase,
    ) -> McpBootstrapFailure:
        diagnostic = ExceptionDiagnosticFields.from_exception(exception)
        return cls(
            phase=phase,
            exception_type=diagnostic.exception_type,
            message=diagnostic.message,
        )

    def payload(self) -> McpBootstrapFailurePayloadWire:
        return McpBootstrapFailurePayloadAuthority.as_wire(self)


def build_bootstrap_failure_server(
    exception: BaseException,
    phase: McpBootstrapFailurePhase = McpBootstrapFailurePhase.BUILD_SERVER,
) -> FastMCP:
    """Build a minimal MCP server that reports startup failure through health."""
    from mcp.server.fastmcp import FastMCP

    failure = McpBootstrapFailure.for_bootstrap_phase(exception, phase)
    app = _active_app()
    server = FastMCP(app.display_name, instructions=mcp_bootstrap_server_instructions())

    @server.tool(name=ToolName("health_check").qualified(app))
    def health_check() -> McpBootstrapFailurePayloadWire:
        """Report why the full MCP server could not start."""
        return failure.payload()

    @server.tool(name=ToolName("bootstrap_failure").qualified(app))
    def bootstrap_failure() -> McpBootstrapFailurePayloadWire:
        """Return the MCP startup failure payload."""
        return failure.payload()

    return server


def build_bootstrapped_server(
    capability_surface_profile: LocalCapabilitySurfaceProfile | None = None,
    *,
    main_thread_dispatcher: McpMainThreadDispatcher | None = None,
) -> FastMCP:
    """Build the full application MCP server, or a fail-soft bootstrap server."""
    try:
        from arraypipe.mcp.server import build_server

        return build_server(
            main_thread_dispatcher=main_thread_dispatcher,
            capability_surface_profile=(
                DesktopLocalCapabilitySurfaceProfile()
                if capability_surface_profile is None
                else capability_surface_profile
            )
        )
    except Exception as exc:
        return build_bootstrap_failure_server(
            exc, McpBootstrapFailurePhase.BUILD_SERVER
        )


MCP_SERVE_TRANSPORT_ARGUMENT = "--serve"
MCP_SERVE_TRANSPORT_SOCKET = "socket"
MCP_SERVE_TRANSPORT_STDIO = "stdio"
MCP_SOCKET_PATH_ARGUMENT = "--socket-path"
MCP_SOCKET_IDLE_EXIT_ARGUMENT = "--idle-exit-seconds"


def run_bootstrapped_server(
    capability_surface_profile: LocalCapabilitySurfaceProfile | None = None,
    *,
    serve_transport: str = MCP_SERVE_TRANSPORT_STDIO,
    socket_path=None,
    idle_exit_seconds: float | None = None,
) -> None:
    """Run the application MCP server on the requested transport.

    The stdio transport owns the process protocol channel for exactly one
    session, matching MCP host clients. The socket transport keeps one
    constructed server resident and serves each client connection as an
    independent session, which lets development clients reuse server
    construction across command invocations.
    """

    if serve_transport == MCP_SERVE_TRANSPORT_SOCKET:
        _run_resident_socket_server(
            capability_surface_profile,
            socket_path=socket_path,
            idle_exit_seconds=idle_exit_seconds,
        )
        return

    with McpStdioTransport.reserve_process_stdio() as stdio_transport:
        try:
            server = build_bootstrapped_server(
                capability_surface_profile,
                main_thread_dispatcher=stdio_transport.execution.dispatcher,
            )
            stdio_transport.run(server)
        except Exception as exc:
            stdio_transport.run(
                build_bootstrap_failure_server(
                    exc,
                    McpBootstrapFailurePhase.RUN_SERVER,
                )
            )


def _run_resident_socket_server(
    capability_surface_profile: LocalCapabilitySurfaceProfile | None = None,
    *,
    socket_path=None,
    idle_exit_seconds: float | None = None,
) -> None:
    """Build the server once and keep serving sessions on a unix socket."""


    surface_name = (
        capability_surface_profile.name
        if capability_surface_profile is not None
        else "default"
    )
    resolved_socket_path = (
        Path(socket_path)
        if socket_path is not None
        else mcp_dev_socket_path(surface_name)
    )
    transport = McpSocketTransport(
        resolved_socket_path,
        idle_exit_seconds=(
            MCP_SOCKET_IDLE_EXIT_SECONDS_DEFAULT
            if idle_exit_seconds is None
            else idle_exit_seconds
        ),
    )
    try:
        server = build_bootstrapped_server(
            capability_surface_profile,
            main_thread_dispatcher=transport.execution.dispatcher,
        )
    except Exception as exc:
        transport._log(
            "build_failed",
            exception_type=type(exc).__name__,
            message=str(exc),
        )
        raise SystemExit(1) from exc
    transport.serve(server)


def _build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(description=f"Run the {_active_app().display_name} MCP stdio server.")
    parser.add_argument(
        "--surface",
        choices=LocalCapabilitySurfaceProfile.names(),
        default=os.environ.get(
            mcp_local_surface_environment_variable(),
            DesktopLocalCapabilitySurfaceProfile.name,
        ),
        help=(
            "Capability surface exposed to the MCP client. The default desktop "
            "surface keeps normal UI and viewer workflows while hiding headless, "
            "runtime-server, fallback, and expert-only tools."
        ),
    )
    parser.add_argument(
        MCP_SERVE_TRANSPORT_ARGUMENT,
        choices=(MCP_SERVE_TRANSPORT_STDIO, MCP_SERVE_TRANSPORT_SOCKET),
        default=MCP_SERVE_TRANSPORT_STDIO,
        help=(
            "Protocol transport. stdio serves one session on the process "
            "channel for MCP host clients; socket keeps the constructed "
            "server resident for development clients."
        ),
    )
    parser.add_argument(
        MCP_SOCKET_PATH_ARGUMENT,
        default=None,
        help="Unix socket path for the resident socket transport.",
    )
    parser.add_argument(
        MCP_SOCKET_IDLE_EXIT_ARGUMENT,
        type=float,
        default=None,
        help="Seconds of connection inactivity before the resident server exits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:

    disabled_level = logging.root.manager.disable
    try:
        if os.getenv(mcp_verbose_environment_variable()) is None:
            logging.disable(logging.INFO)
        args = _build_parser().parse_args(argv)
        run_bootstrapped_server(
            LocalCapabilitySurfaceProfile.for_name(args.surface),
            serve_transport=args.serve,
            socket_path=args.socket_path,
            idle_exit_seconds=args.idle_exit_seconds,
        )
    finally:
        logging.disable(disabled_level)
