"""MCP development client for the active ArrayPipe application checkout."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shlex
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TextIO

from arraypipe.agent.capability_declarations import LocalCapabilitySurfaceProfile
from arraypipe.application import Application, ApplicationNotActive
from arraypipe.mcp.dev_client_call_models import McpDevCliUsageError
from arraypipe.mcp.dev_client_command_base import McpDevCommandSpec
from arraypipe.mcp.dev_client_models import (
    McpDevToolBatchResponse,
    McpDevToolListResponse,
)
from arraypipe.mcp.dev_client_wire_models import (
    DEFAULT_REGISTRY_DISCOVERY_TIMEOUT_SECONDS,
    McpDevServerSpec,
)

import tempfile
from dataclasses import dataclass
from typing import Self
from python_introspect import JsonObject, to_jsonable
from arraypipe.agent.capability_declarations import (
    FullLocalCapabilitySurfaceProfile,
)
from arraypipe.mcp.dev_client_cli_parsers import require_json_object_payload
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_transport import open_mcp_dev_session
from arraypipe.mcp.dev_client_wire_models import (
    captured_server_stderr_tail,
)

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



@dataclass(frozen=True, slots=True)
class McpDevCommandExecution:
    """One canonical dev-client command executed on a persistent MCP session."""

    argv: tuple[str, ...]
    payload: JsonObject
    rendered_output: str
    returncode: int
    server_stderr_tail: str | None

class McpDevClient:
    """Synchronous command client backed by one initialized MCP stdio session."""

    def __init__(
        self,
        python_executable: str = sys.executable,
        *,
        surface_profile: LocalCapabilitySurfaceProfile | None = None,
        initialize_timeout_seconds: float = DEFAULT_REGISTRY_DISCOVERY_TIMEOUT_SECONDS,
        server_stderr: TextIO | None = None,
        use_resident_server: bool | None = None,
        stdin_context: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        self.server_spec = McpDevServerSpec(
            python_executable,
            surface_profile=(
                FullLocalCapabilitySurfaceProfile()
                if surface_profile is None
                else surface_profile
            ),
        )
        self.initialize_timeout_seconds = initialize_timeout_seconds
        self._parser = _build_parser()
        self._runner = asyncio.Runner()
        self._owns_server_stderr = server_stderr is None
        self._server_stderr = (
            tempfile.TemporaryFile(
                mode="w+",
                encoding="utf-8",
                errors="replace",
            )
            if server_stderr is None
            else server_stderr
        )
        self._session = McpDevStdioSession(self.server_spec, self._server_stderr)
        self._session_cm = None
        self._use_resident_server = use_resident_server
        self._stdin_context = stdin_context
        self._session_started = False
        self._closed = False

    async def _start(self) -> None:
        self._session_cm = open_mcp_dev_session(
            self.server_spec,
            self._server_stderr,
            initialize_timeout_seconds=self.initialize_timeout_seconds,
            use_resident_server=self._use_resident_server,
            stdio_session_factory=lambda: McpDevStdioSession(
                self.server_spec, self._server_stderr
            ),
        )
        self._session = await self._session_cm.__aenter__()
        self._session_started = True

    def start(self) -> McpDevClient:
        """Start and initialize the owned stdio session."""
        if self._session_started or self._closed:
            raise RuntimeError("MCP dev client cannot be started in its current state.")
        try:
            self._runner.run(self._start())
        except BaseException:
            self.close()
            raise
        return self

    def __enter__(self) -> Self:
        return self.start()

    async def _execute_session(
        self,
        command_spec: McpDevCommandSpec,
        args: argparse.Namespace,
    ) -> McpDevToolBatchResponse | McpDevToolListResponse:
        command_spec.prepare_input(args, stdin_context=self._stdin_context)
        prepared_calls = command_spec.calls_from_args(args)
        for call in prepared_calls:
            call.require_surface_profile(self.server_spec.surface_profile)
        return await command_spec.run_session(
            self._session,
            args,
            prepared_calls=prepared_calls,
        )

    def execute(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> McpDevCommandExecution:
        """Execute one command with an optional transport-inactivity override."""
        if not self._session_started or self._closed:
            raise RuntimeError("MCP dev client is not active.")
        normalized_argv = tuple(argv)
        args = self._parser.parse_args(normalized_argv)
        if timeout_seconds is not None:
            args.timeout_seconds = timeout_seconds
        command_spec = McpDevCommandSpec.for_name(args.command)
        try:
            response = self._runner.run(self._execute_session(command_spec, args))
        except McpDevCliUsageError:
            raise
        except Exception as exc:
            response = command_spec.transport_failure_response(
                self.server_spec,
                command_spec.execution_phase,
                exc,
                server_stderr_tail=captured_server_stderr_tail(self._server_stderr),
            )
        payload = require_json_object_payload(to_jsonable(response))
        returncode = 0 if args.allow_error_payloads else int(response.has_errors())
        return McpDevCommandExecution(
            argv=normalized_argv,
            payload=payload,
            rendered_output=command_spec.render_result(response, args),
            returncode=returncode,
            server_stderr_tail=captured_server_stderr_tail(self._server_stderr),
        )

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._session_started and self._session_cm is not None:
                self._runner.run(self._session_cm.__aexit__(None, None, None))
                self._session_cm = None
        finally:
            self._session_started = False
            self._runner.close()
            if self._owns_server_stderr:
                self._server_stderr.close()
            self._closed = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()



def write_stdout(text: str) -> bool:
    """Write CLI output without traceback when downstream pipes close early."""
    try:
        sys.stdout.write(text)
        sys.stdout.write("\n")
        sys.stdout.flush()
    except BrokenPipeError:
        sys.stdout = open(os.devnull, "w")
        return False
    return True


async def _run_async(
    args: argparse.Namespace,
) -> McpDevToolBatchResponse | McpDevToolListResponse:
    server_spec = McpDevServerSpec(
        args.python,
        surface_profile=LocalCapabilitySurfaceProfile.for_name(args.surface),
    )
    return await McpDevCommandSpec.for_name(args.command).run(server_spec, args)


_SHELL_COMMAND_NAMES = frozenset((_SHELL_COMMAND_NAME, *_SHELL_COMMAND_ALIASES))


def _persistent_command_argv(
    command_line: str,
    args: argparse.Namespace,
) -> tuple[str, ...]:
    command_argv = tuple(shlex.split(command_line))
    if command_argv[:1] and command_argv[0] in _SHELL_COMMAND_NAMES:
        raise McpDevCliUsageError(
            "A persistent shell cannot start another shell session."
        )
    prefix = ["--timeout-seconds", str(args.timeout_seconds)]
    if args.allow_error_payloads:
        prefix.append("--allow-error-payloads")
    return (*prefix, *command_argv)


@contextmanager
def _persistent_shell_terminal(
    stdin: TextIO,
) -> Iterator[Callable[[], AbstractContextManager[None]]]:
    """Own terminal mode for the whole session, including queued commands."""
    if os.name != "posix":
        yield nullcontext
        return
    # input() uses this standard editor's native hook, not canonical line assembly.
    import readline  # noqa: F401
    import termios
    import tty

    descriptor = stdin.fileno()
    original_mode = termios.tcgetattr(descriptor)

    @contextmanager
    def source_input() -> Iterator[None]:
        # Preserve the existing stdin-source EOF and exact-byte semantics.
        # Re-enter command mode immediately after preparation, not after a tool.
        termios.tcsetattr(descriptor, termios.TCSANOW, original_mode)
        try:
            yield
        finally:
            tty.setcbreak(descriptor, termios.TCSANOW)

    try:
        # TCSANOW preserves input already queued; TCSAFLUSH would discard it.
        tty.setcbreak(descriptor, termios.TCSANOW)
        yield source_input
    finally:
        termios.tcsetattr(descriptor, termios.TCSANOW, original_mode)


def _shell_prompt() -> str:
    try:
        app_name = Application.active().name
    except ApplicationNotActive:
        app_name = "arraypipe"
    return f"{app_name}-mcp-dev> "


def _verbose_env_var() -> str:
    try:
        return Application.active().environment_variable("MCP_DEV_CLIENT_VERBOSE")
    except ApplicationNotActive:
        return "ARRAYPIPE_MCP_DEV_CLIENT_VERBOSE"


def _run_persistent_shell(
    args: argparse.Namespace,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run line-oriented commands through one initialized current-source server."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    command_lines = args.command_lines
    interactive = command_lines is None and stdin.isatty()
    aggregate_returncode = 0
    profile = LocalCapabilitySurfaceProfile.for_name(args.surface)
    prompt = "" if args.no_prompt else _shell_prompt()

    try:
        with (
            _persistent_shell_terminal(stdin)
            if interactive
            else nullcontext(nullcontext)
        ) as stdin_context, McpDevClient(
            args.python,
            surface_profile=profile,
            initialize_timeout_seconds=max(
                args.timeout_seconds,
                DEFAULT_REGISTRY_DISCOVERY_TIMEOUT_SECONDS,
            ),
            use_resident_server=args.resident_server,
            stdin_context=stdin_context,
        ) as client:
            while True:
                if command_lines is None:
                    if interactive:
                        try:
                            command_line = input(prompt) + "\n"
                        except EOFError:
                            break
                    else:
                        command_line = stdin.readline()
                    if command_line == "":
                        break
                else:
                    if not command_lines:
                        break
                    command_line = command_lines.pop(0)

                stripped_line = command_line.strip()
                if not stripped_line or stripped_line.startswith("#"):
                    continue
                if stripped_line in {"exit", "quit"}:
                    break
                try:
                    command_argv = _persistent_command_argv(stripped_line, args)
                    execution = client.execute(command_argv)
                except (McpDevCliUsageError, ValueError) as exc:
                    stderr.write(f"error: {exc}\n")
                    aggregate_returncode = 2
                except SystemExit as exc:
                    aggregate_returncode = max(
                        aggregate_returncode,
                        int(exc.code) if isinstance(exc.code, int) else 2,
                    )
                else:
                    stdout.write(execution.rendered_output)
                    stdout.write("\n")
                    stdout.flush()
                    aggregate_returncode = max(
                        aggregate_returncode,
                        execution.returncode,
                    )
                if args.stop_on_error and aggregate_returncode:
                    break
    except Exception as exc:
        stderr.write(f"MCP persistent session failed: {exc}\n")
        return 1
    return aggregate_returncode


def main(argv: Sequence[str] | None = None) -> int:
    disabled_level = logging.root.manager.disable
    registry_logger = logging.getLogger("metaclass_registry.cache")
    registry_level = registry_logger.level
    try:
        if os.getenv(_verbose_env_var()) is None:
            logging.disable(logging.WARNING)
        else:
            registry_logger.setLevel(logging.WARNING)
        parser = _build_parser()
        args = parser.parse_args(argv)
        if args.command == _SHELL_COMMAND_NAME:
            return _run_persistent_shell(args)
        command_spec = McpDevCommandSpec.for_name(args.command)
        try:
            response = asyncio.run(_run_async(args))
        except McpDevCliUsageError as exc:
            parser.error(str(exc))
        if not write_stdout(command_spec.render_result(response, args)):
            return 0
        if args.allow_error_payloads:
            return 0
        return int(response.has_errors())
    finally:
        logging.disable(disabled_level)
        registry_logger.setLevel(registry_level)


if __name__ == "__main__":
    raise SystemExit(main())
