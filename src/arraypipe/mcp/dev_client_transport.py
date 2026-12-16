"""Wire transport, JSON-RPC sessions, and response models for the MCP dev client."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TextIO

from arraypipe.application import Application
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import McpDevSocketSession
from arraypipe.mcp.dev_client_wire_models import (
    McpDevJsonRpcError,
    McpDevProtocolError,
    McpDevServerSpec,
)
from arraypipe.mcp.socket import (
    mcp_dev_socket_path,
    mcp_socket_session_log_path,
    probe_socket_alive,
    wait_for_socket,
)
from arraypipe.util.process_environment import BOOL_TRUE_STRINGS


from arraypipe.mcp.bootstrap import (
    MCP_SERVE_TRANSPORT_ARGUMENT,
    MCP_SERVE_TRANSPORT_SOCKET,
    MCP_SOCKET_PATH_ARGUMENT,
)


socket_ready_timeout_seconds: float = 12.0


daemon_failure_marker_window_seconds: float = 300.0


def mcp_dev_transport_authority_daemon_enabled() -> bool:
    """Return whether the daemon environment variable opts in."""

    env_var = Application.active().environment_variable("MCP_DEV_DAEMON")
    return os.getenv(env_var, "").strip().lower() in BOOL_TRUE_STRINGS


def mcp_dev_transport_authority_spawn_failure_marker_path(socket_path: Path) -> Path:
    return socket_path.with_name(socket_path.name + ".spawn-failed")


def mcp_dev_transport_authority_record_spawn_failure(socket_path: Path) -> None:
    """Record one failed resident-server bring-up for a cooldown window."""

    marker = mcp_dev_transport_authority_spawn_failure_marker_path(socket_path)
    try:
        marker.write_text(str(time.time()), encoding="utf-8")
    except OSError:
        pass


def mcp_dev_transport_authority_recent_spawn_failure(socket_path: Path) -> bool:
    marker = mcp_dev_transport_authority_spawn_failure_marker_path(socket_path)
    try:
        recorded = float(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (time.time() - recorded) < daemon_failure_marker_window_seconds


def mcp_dev_transport_authority_clear_spawn_failure(socket_path: Path) -> None:
    try:
        mcp_dev_transport_authority_spawn_failure_marker_path(socket_path).unlink()
    except FileNotFoundError:
        return
    except OSError:
        return


def mcp_dev_transport_authority_resident_server_launch_arguments(socket_path: Path, server_spec: McpDevServerSpec) -> tuple[str, ...]:
    """Project one server spec to resident-server process arguments."""

    return (
        *server_spec.process_args(),
        MCP_SERVE_TRANSPORT_ARGUMENT,
        MCP_SERVE_TRANSPORT_SOCKET,
        MCP_SOCKET_PATH_ARGUMENT,
        str(socket_path),
    )


def mcp_dev_transport_authority_spawn_resident_server(socket_path: Path, server_spec: McpDevServerSpec, server_stderr: TextIO) -> subprocess.Popen:
    """Launch one detached resident server for this checkout/surface.

        The resident process always logs to the shared daemon log file so a
        startup failure stays diagnosable after the client returns.
        """

    socket_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(mcp_socket_session_log_path(socket_path), "ab")
    try:
        return subprocess.Popen(
            (
                server_spec.python_executable,
                *mcp_dev_transport_authority_resident_server_launch_arguments(socket_path, server_spec),
            ),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=server_spec.environment(),
            start_new_session=True,
        )
    finally:
        log_file.close()


@asynccontextmanager
async def open_mcp_dev_session(
    server_spec: McpDevServerSpec,
    server_stderr: TextIO,
    *,
    initialize_timeout_seconds: float,
    use_resident_server: bool | None = None,
    stdio_session_factory: Callable[[], McpDevStdioSession] | None = None,
):
    """Yield an initialized MCP dev session, reusing the resident server.

    Transport selection: connect to the resident server's socket when it is
    live, otherwise launch one detached resident server and wait for it. When
    the socket transport is unavailable or disabled, fall back to the
    per-command stdio session without changing any protocol behavior.
    """


    def _default_stdio_session() -> McpDevStdioSession:
        return McpDevStdioSession(server_spec, server_stderr)

    new_stdio_session = stdio_session_factory or _default_stdio_session

    resident_requested = (
        mcp_dev_transport_authority_daemon_enabled()
        if use_resident_server is None
        else use_resident_server
    )
    if not resident_requested:
        async with new_stdio_session() as session:
            await session.initialize(timeout_seconds=initialize_timeout_seconds)
            yield session
        return

    socket_path = mcp_dev_socket_path(server_spec.surface_profile.name)

    @asynccontextmanager
    async def _socket_session():
        async with McpDevSocketSession(server_spec, server_stderr, socket_path) as s:
            await s.initialize(timeout_seconds=initialize_timeout_seconds)
            yield s

    if probe_socket_alive(socket_path):
        mcp_dev_transport_authority_clear_spawn_failure(socket_path)
        async with AsyncExitStack() as connected_session:
            try:
                session = await connected_session.enter_async_context(_socket_session())
            except (OSError, McpDevProtocolError, McpDevJsonRpcError):
                pass
            else:
                # Only establishment failures can select another transport.
                # Once yielded, a request may have taken effect: propagate its
                # failure without spawning a server or yielding a second time.
                yield session
                return

    if mcp_dev_transport_authority_recent_spawn_failure(socket_path):
        async with new_stdio_session() as session:
            await session.initialize(timeout_seconds=initialize_timeout_seconds)
            yield session
        return

    try:
        mcp_dev_transport_authority_spawn_resident_server(socket_path, 
            server_spec,
            server_stderr,
        )
    except OSError:
        async with new_stdio_session() as session:
            await session.initialize(timeout_seconds=initialize_timeout_seconds)
            yield session
        return

    if not wait_for_socket(
        socket_path,
        timeout_seconds=socket_ready_timeout_seconds,
    ):
        mcp_dev_transport_authority_record_spawn_failure(socket_path)
        async with new_stdio_session() as session:
            await session.initialize(timeout_seconds=initialize_timeout_seconds)
            yield session
        return

    async with _socket_session() as session:
        yield session
