from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

from arraypipe.application import Application
from arraypipe.callable.callable_declarations import CallableImportIdentityFields
from arraypipe.config.streaming_config_declarations import ViewerFamily
from arraypipe.config.streaming_config_factory import ViewerProcessLaunchConfig
from arraypipe.runtime.viewer.viewer_launch_environment import (
    ViewerLaunchContext,
    ViewerProcessPlatform,
    ViewerQtEnvironmentPolicy,
)
from arraypipe.util.import_authority import RuntimeImportAuthority
from zmqruntime.config import TransportMode
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy


ViewerLaunchLiteral: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True)
class ViewerFamilyIdentity:
    """Inherited viewer identity for runtime protocol records."""

    viewer_family: type[ViewerFamily]


@dataclass(slots=True)
class ViewerGraphicalSessionUnavailableError(RuntimeError):
    """Raised before spawn when a detached interactive viewer has no GUI session."""

    viewer_family: type[ViewerFamily]
    port: int

    def __str__(self) -> str:
        return (
            f"Cannot launch detached {self.viewer_family.display_name} viewer on port "
            f"{self.port}: no authoritative graphical session is available."
        )


@dataclass(frozen=True, slots=True)
class DetachedViewerPythonExpression:
    """One expression allowed in generated detached-viewer Python."""

    source: str

    @classmethod
    def literal(cls, value: ViewerLaunchLiteral) -> DetachedViewerPythonExpression:
        return cls(repr(value))

    @classmethod
    def symbol(cls, name: str) -> DetachedViewerPythonExpression:
        if not name.isidentifier():
            raise ValueError(
                f"Detached viewer symbol is not a valid identifier: {name!r}"
            )
        return cls(name)


@dataclass(frozen=True, slots=True)
class DetachedViewerPythonArguments:
    """Nominal argument list for detached-viewer entrypoint code generation."""

    expressions: tuple[DetachedViewerPythonExpression, ...] = ()

    @classmethod
    def from_literals(
        cls,
        *values: ViewerLaunchLiteral,
    ) -> DetachedViewerPythonArguments:
        return cls(
            tuple(DetachedViewerPythonExpression.literal(value) for value in values)
        )

    def append(
        self,
        *expressions: DetachedViewerPythonExpression,
    ) -> DetachedViewerPythonArguments:
        return type(self)((*self.expressions, *expressions))

    def render(self) -> str:
        return ",\n".join(expression.source for expression in self.expressions)


@dataclass(frozen=True, slots=True)
class DetachedViewerLaunchLog:
    """Bounded diagnostics reader for one authoritative detached-viewer log."""

    path: Path
    max_bytes: int = 8192
    max_lines: int = 40

    def tail(self) -> str:
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                offset = max(0, size - self.max_bytes)
                handle.seek(offset)
                payload = handle.read(self.max_bytes)
        except (FileNotFoundError, PermissionError, OSError):
            return ""

        if offset:
            _partial_line, separator, payload = payload.partition(b"\n")
            if not separator:
                return ""
        lines = payload.decode(errors="replace").splitlines()
        return "\n".join(lines[-self.max_lines :])


class DetachedViewerLaunchFailure(RuntimeError):
    """Detached viewer startup error plus its durable bounded diagnostics."""

    def __init__(
        self,
        *,
        viewer_family: type[ViewerFamily],
        port: int,
        cause: Exception,
        log_file: Path,
        log_tail: str,
    ) -> None:
        self.viewer_family = viewer_family
        self.port = port
        self.cause = cause
        self.log_file = log_file
        self.log_tail = log_tail
        details = (
            f"\nLast bounded launch-log output:\n{log_tail}"
            if log_tail
            else "\nThe launch log contained no readable output."
        )
        super().__init__(f"{cause}\nDetached viewer log: {log_file}{details}")


@dataclass(frozen=True, kw_only=True)
class ViewerProcessPortLaunchRequest:
    """Shared port and process launch configuration for viewer server processes."""

    __slots__ = ()

    port: int
    process_launch: ViewerProcessLaunchConfig = field(
        default_factory=ViewerProcessLaunchConfig
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerServerLaunchRequest(ViewerProcessPortLaunchRequest):
    """Shared launch request fields for viewer server processes."""

    log_file_path: str | None = None
    transport_mode: TransportMode = TransportMode.IPC


@dataclass(frozen=True, slots=True, kw_only=True)
class DetachedViewerLaunchRequest(ViewerFamilyIdentity, ViewerProcessPortLaunchRequest):
    """Authoritative detached launch request for a viewer process."""

    python_code: str
    log_file: Path
    cwd: Path = field(default_factory=Path.cwd)
    launch_context: ViewerLaunchContext = field(
        default_factory=ViewerLaunchContext.inherited_graphical_session
    )
    platform: ViewerProcessPlatform = field(
        default_factory=ViewerProcessPlatform.current
    )

    @classmethod
    def log_file_for(
        cls,
        *,
        viewer_family: type[ViewerFamily],
        port: int,
        log_dir: Path | None = None,
    ) -> Path:
        launch_log_dir = Application.active().xdg_paths().log_dir() if log_dir is None else log_dir
        return launch_log_dir / (f"{viewer_family.wire_value}_detached_port_{port}.log")

    def command(self) -> list[str]:
        launch_policy = BackgroundProcessLaunchPolicy.current(detached=True)
        return [
            launch_policy.python_executable(sys.executable),
            "-c",
            self.python_code,
        ]

    def failure(self, cause: Exception) -> DetachedViewerLaunchFailure:
        """Project one startup exception through this request's log authority."""
        return DetachedViewerLaunchFailure(
            viewer_family=self.viewer_family,
            port=self.port,
            cause=cause,
            log_file=self.log_file,
            log_tail=DetachedViewerLaunchLog(self.log_file).tail(),
        )

    def launch(self) -> subprocess.Popen[bytes]:
        if not self.launch_context.graphical_session_available:
            raise ViewerGraphicalSessionUnavailableError(
                viewer_family=self.viewer_family,
                port=self.port,
            )
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        launch_env = self.launch_context.child_environment(os.environ)
        ViewerQtEnvironmentPolicy(
            platform=self.platform,
            font_dpi=self.process_launch.qt_font_dpi,
        ).apply_to(launch_env)
        log_handle = self.log_file.open("w")
        launch_policy = BackgroundProcessLaunchPolicy.current(detached=True)
        return subprocess.Popen(
            self.command(),
            env=launch_env,
            cwd=str(self.cwd),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            **launch_policy.popen_arguments(),
        )


@dataclass(frozen=True, kw_only=True)
class DetachedViewerServerEntrypointSpec(
    ViewerFamilyIdentity,
    CallableImportIdentityFields,
):
    """Declared server function used to launch one detached viewer family."""

    extra_imports: tuple[str, ...] = ()

    def log_file_for(self, port: int) -> Path:
        return DetachedViewerLaunchRequest.log_file_for(
            viewer_family=self.viewer_family,
            port=port,
        )

    def python_code(
        self,
        import_authority: RuntimeImportAuthority,
        *,
        transport_mode: TransportMode,
        arguments: DetachedViewerPythonArguments,
    ) -> str:
        transport_name = transport_mode.name
        rendered_arguments = arguments.render()
        call_arguments = "\n".join(
            f"    {line}" for line in rendered_arguments.splitlines()
        )
        lines = [
            "import os",
            "import sys",
            "",
            'if os.name == "posix":',
            "    try:",
            "        os.setsid()",
            "    except OSError:",
            "        pass",
            "",
            f"sys.path.insert(0, {str(import_authority.import_root)!r})",
            "",
            "try:",
            f"    from {self.module_name} import {self.function_name}",
            "    from zmqruntime.config import TransportMode",
        ]
        lines.extend(f"    {extra_import}" for extra_import in self.extra_imports)
        lines.extend(
            [
                "",
                f"    transport_mode = TransportMode.{transport_name}",
                f"    {self.function_name}(",
                call_arguments,
                "    )",
                "except Exception as error:",
                "    import logging",
                "    import traceback",
                "",
                f'    logger = logging.getLogger("{Application.active().name}.runtime.detached_viewer")',
                '    logger.error("Detached viewer error: %s", error)',
                "    logger.error(traceback.format_exc())",
                "    sys.exit(1)",
            ]
        )
        return "\n".join(lines)

    def launch_request(
        self,
        *,
        port: int,
        transport_mode: TransportMode,
        arguments: DetachedViewerPythonArguments,
        log_file: Path,
        cwd: Path | None = None,
        launch_context: ViewerLaunchContext | None = None,
        import_authority: RuntimeImportAuthority | None = None,
        process_launch: ViewerProcessLaunchConfig | None = None,
    ) -> DetachedViewerLaunchRequest:
        if cwd is None:
            cwd = Path.cwd()
        if launch_context is None:
            launch_context = ViewerLaunchContext.inherited_graphical_session()
        if import_authority is None:
            import_authority = Application.active().import_authority().current()
        if process_launch is None:
            process_launch = ViewerProcessLaunchConfig()
        return DetachedViewerLaunchRequest(
            viewer_family=self.viewer_family,
            port=port,
            python_code=self.python_code(
                import_authority,
                transport_mode=transport_mode,
                arguments=arguments,
            ),
            log_file=log_file,
            cwd=cwd,
            launch_context=launch_context,
            process_launch=process_launch,
        )
