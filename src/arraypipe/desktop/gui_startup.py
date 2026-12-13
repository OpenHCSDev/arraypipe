"""Early desktop-startup feedback for ArrayPipe desktop applications.

This module intentionally imports only the Python standard library and
zmqruntime's standard-library-only process-launch policy at module load time.
The progress window runs in a small child process so it can be visible while
the main process imports and constructs the real Qt application.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib import import_module
from threading import Event, Lock, Thread
from typing import IO

from arraypipe.desktop.gui_startup_window import (
    _PAINTED_EVENT_KIND,
    GuiStartupAppSpec,
    _FailureStartupEvent,
    _OutputStartupEvent,
    _ReadyStartupEvent,
    _run_startup_window_child,
    _StartupEvent,
)
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy

_STARTUP_WINDOW_CHILD_ARGUMENT = "--startup-window-child"
_STARTUP_FIRST_PAINT_TIMEOUT_SECONDS = 15.0


class GuiStartupProgressReporterABC(ABC):
    """Progress surface consumed by the authoritative GUI launch path."""

    @abstractmethod
    def ready(self) -> None:
        """Close the progress surface after the main window is painted."""

    @abstractmethod
    def fail(self, message: str, detail: str = "") -> None:
        """Keep the progress surface open and expose a startup failure."""


class GuiStartupProgressController(GuiStartupProgressReporterABC):
    """Own one best-effort startup-window child process."""

    def __init__(
        self,
        process: subprocess.Popen[str] | None,
        *,
        spec: GuiStartupAppSpec,
    ) -> None:
        self._process = process
        self._spec = spec
        self._stream: IO[str] | None = process.stdin if process is not None else None
        self._lock = Lock()
        self._failed = False
        self._closed = False
        self._finish_callbacks: list[Callable[[], None]] = []

    @classmethod
    def start(cls, spec: GuiStartupAppSpec) -> GuiStartupProgressController:
        """Start the lightweight progress window without blocking GUI startup."""
        if os.environ.get(spec.progress_env_var, "1") == "0":
            return cls(None, spec=spec)

        launch_policy = BackgroundProcessLaunchPolicy.current()
        command = [
            launch_policy.python_executable(sys.executable),
            "-m",
            spec.child_module_name,
            _STARTUP_WINDOW_CHILD_ARGUMENT,
        ]
        popen_arguments: dict[str, object] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "bufsize": 1,
        }
        popen_arguments.update(launch_policy.popen_arguments())

        try:
            process = subprocess.Popen(command, **popen_arguments)
        except (OSError, ValueError):
            return cls(None, spec=spec)
        controller = cls(process, spec=spec)
        controller._observe_first_paint(
            wait=spec.handoff_event_env_var not in os.environ
        )
        return controller

    @property
    def active(self) -> bool:
        """Whether a startup window is currently accepting output."""
        return not self._closed and self._stream is not None

    def output(self, message: str, *, stream_name: str) -> None:
        """Mirror one real terminal line into the startup window."""
        self._send(
            _OutputStartupEvent,
            message=message,
            stream_name=stream_name,
        )

    def add_finish_callback(self, callback: Callable[[], None]) -> None:
        """Run a cleanup callback immediately before the progress stream closes."""
        if self._closed:
            callback()
            return
        self._finish_callbacks.append(callback)

    def ready(self) -> None:
        # If the Qt progress child was disabled or never painted, retain the
        # native Windows surface until the actual main-window readiness event.
        _signal_native_startup_handoff(self._spec.handoff_event_env_var)
        self._run_finish_callbacks()
        self._send(_ReadyStartupEvent)
        self._finish_stream()

    def fail(self, message: str, detail: str = "") -> None:
        self._failed = True
        self._run_finish_callbacks()
        self._send(
            _FailureStartupEvent,
            message=message,
            detail=detail,
        )
        self._finish_stream()

    def close_unless_failed(self) -> None:
        """Close a still-active non-failure window during early termination."""
        if not self._failed:
            self.ready()

    def _run_finish_callbacks(self) -> None:
        callbacks, self._finish_callbacks = self._finish_callbacks, []
        for callback in callbacks:
            callback()

    def _observe_first_paint(self, *, wait: bool) -> bool:
        """Observe the child's first paint and hand off native feedback."""
        if self._process is None:
            return False

        stream = self._process.stdout
        if stream is None:
            return False
        painted = Event()
        observation_complete = Event()

        def _read_first_paint() -> None:
            try:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if event.get("kind") == _PAINTED_EVENT_KIND:
                        painted.set()
                        _signal_native_startup_handoff(
                            self._spec.handoff_event_env_var
                        )
                        return
            finally:
                try:
                    stream.close()
                except OSError:
                    pass
                observation_complete.set()

        Thread(
            target=_read_first_paint,
            name=f"{self._spec.thread_prefix}-startup-first-paint",
            daemon=True,
        ).start()
        if not wait:
            return True
        observation_complete.wait(timeout=_STARTUP_FIRST_PAINT_TIMEOUT_SECONDS)
        return painted.is_set()

    def _send(self, kind: type[_StartupEvent], **payload: str) -> None:
        with self._lock:
            if self._closed or self._stream is None:
                return
            event = {"kind": kind.wire_kind, **payload}
            try:
                self._stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                self._stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                self._finish_stream_locked()

    def _finish_stream(self) -> None:
        with self._lock:
            self._finish_stream_locked()

    def _finish_stream_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
            self._stream = None
        if self._process is not None:
            process = self._process
            Thread(
                target=process.wait,
                name=f"{self._spec.thread_prefix}-startup-window-reaper",
                daemon=True,
            ).start()


def _signal_native_startup_handoff(handoff_event_env_var: str) -> bool:
    """Signal the Windows launcher only after the Qt startup child has painted."""
    event_name = os.environ.get(handoff_event_env_var)
    if sys.platform != "win32" or not event_name:
        return False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_event = kernel32.OpenEventW
    open_event.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    open_event.restype = ctypes.c_void_p
    set_event = kernel32.SetEvent
    set_event.argtypes = [ctypes.c_void_p]
    set_event.restype = ctypes.c_int
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int

    event_modify_state = 0x0002
    handle = open_event(event_modify_state, False, event_name)
    if not handle:
        return False
    try:
        signaled = bool(set_event(handle))
        if signaled:
            os.environ.pop(handoff_event_env_var, None)
        return signaled
    finally:
        close_handle(handle)


class GuiStartupStreamTee:
    """Preserve one terminal stream while mirroring its emitted lines."""

    def __init__(
        self,
        original: IO[str] | None,
        progress: GuiStartupProgressController,
        *,
        stream_name: str,
    ) -> None:
        self._original = original
        self._progress = progress
        self._stream_name = stream_name
        self._pending = ""
        self._mirroring = True
        self._lock = Lock()

    @property
    def encoding(self) -> str:
        if self._original is None:
            return "utf-8"
        return self._original.encoding or "utf-8"

    @property
    def errors(self) -> str:
        if self._original is None:
            return "strict"
        return self._original.errors or "strict"

    @property
    def closed(self) -> bool:
        return bool(self._original is not None and self._original.closed)

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return bool(self._original is not None and self._original.isatty())

    def fileno(self) -> int:
        if self._original is None:
            raise OSError("The GUI process has no terminal file descriptor.")
        return self._original.fileno()

    def write(self, text: str) -> int:
        written = len(text)
        if self._original is not None:
            result = self._original.write(text)
            if result is not None:
                written = result
        with self._lock:
            if self._mirroring:
                self._pending += text
                self._emit_complete_lines_locked()
        return written

    def flush(self) -> None:
        if self._original is not None:
            self._original.flush()
        with self._lock:
            if self._mirroring and self._pending:
                self._emit_line_locked(self._pending)
                self._pending = ""

    def stop_mirroring(self) -> None:
        """Stop projecting output after the main window becomes ready."""
        with self._lock:
            if not self._mirroring:
                return
            if self._pending:
                self._emit_line_locked(self._pending)
                self._pending = ""
            self._mirroring = False

    def _emit_complete_lines_locked(self) -> None:
        while True:
            newline_index = self._pending.find("\n")
            if newline_index < 0:
                return
            line = self._pending[:newline_index].rstrip("\r")
            self._pending = self._pending[newline_index + 1 :]
            self._emit_line_locked(line)

    def _emit_line_locked(self, line: str) -> None:
        if line:
            self._progress.output(line, stream_name=self._stream_name)


class GuiStartupOutputMirror:
    """Install and restore the startup-only stdout/stderr tee."""

    def __init__(self, progress: GuiStartupProgressController) -> None:
        self._progress = progress
        self._original_stdout: IO[str] | None = None
        self._original_stderr: IO[str] | None = None
        self._stdout_tee: GuiStartupStreamTee | None = None
        self._stderr_tee: GuiStartupStreamTee | None = None
        self._started = False

    def start(self) -> None:
        if self._started or not self._progress.active:
            return
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        self._stdout_tee = GuiStartupStreamTee(
            self._original_stdout,
            self._progress,
            stream_name="stdout",
        )
        self._stderr_tee = GuiStartupStreamTee(
            self._original_stderr,
            self._progress,
            stream_name="stderr",
        )
        sys.stdout = self._stdout_tee
        sys.stderr = self._stderr_tee
        self._started = True
        self._progress.add_finish_callback(self.stop)

    def stop(self) -> None:
        if not self._started:
            return
        assert self._stdout_tee is not None
        assert self._stderr_tee is not None
        self._stdout_tee.stop_mirroring()
        self._stderr_tee.stop_mirroring()
        if sys.stdout is self._stdout_tee:
            sys.stdout = self._original_stdout
        if sys.stderr is self._stderr_tee:
            sys.stderr = self._original_stderr
        self._started = False


def run_gui_startup(spec: GuiStartupAppSpec) -> int | None:
    """Launch the early progress surface, then run the authoritative GUI path."""
    if sys.argv[1:] == [_STARTUP_WINDOW_CHILD_ARGUMENT]:
        return _run_startup_window_child(spec)

    launch_module = import_module(spec.launch_module_name)
    arguments = launch_module.parse_arguments()
    progress = GuiStartupProgressController.start(spec)
    output_mirror = GuiStartupOutputMirror(progress)
    output_mirror.start()
    try:
        return launch_module.main(
            arguments=arguments,
            startup_progress=progress,
        )
    except ImportError as error:
        if "PySide6" in str(error) or "pyqt_gui" in str(error):
            message = (
                "PySide6 GUI dependencies are unavailable. "
                f"Install {spec.display_name} with the '{spec.gui_extra_name}' extra."
            )
            progress.fail(message, traceback.format_exc())
            print(f"ERROR: {message}", file=sys.stderr)
            return 1
        progress.fail(
            f"{spec.display_name} could not import its desktop interface.",
            traceback.format_exc(),
        )
        raise
    except SystemExit as error:
        if error.code not in (None, 0):
            progress.fail(
                f"{spec.display_name} exited during startup.",
                f"Exit status: {error.code}",
            )
        raise
    except BaseException:
        progress.fail(f"{spec.display_name} could not start.", traceback.format_exc())
        raise
    finally:
        output_mirror.stop()
        progress.close_unless_failed()
