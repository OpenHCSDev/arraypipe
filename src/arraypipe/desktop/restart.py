"""Desktop session capture and relaunch without an environment update."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QTimer
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy

import arraypipe.desktop.restart_worker as restart_worker_module
from arraypipe.application import Application
from arraypipe.desktop.restart_session import (
    UPDATE_SESSION_ARGUMENT,
    DesktopRestartEnvironment,
    DesktopRestartError,
    DesktopRestartPurpose,
    DesktopRestartSession,
)


@dataclass(frozen=True, slots=True)
class DesktopWindowRestart:
    """Bind one desktop main window for restart availability, capture, and relaunch."""

    main_window: object

    def capture(
        self,
        *,
        purpose: DesktopRestartPurpose = DesktopRestartPurpose.ZMQ_VERSION,
    ) -> DesktopSessionRestart:
        runtime = DesktopRestartEnvironment.current()
        return DesktopSessionRestart(
            runtime=runtime,
            session=DesktopRestartSession.capture(
                self.main_window,
                purpose=purpose,
            ),
        )

    def available(self) -> bool:
        try:
            DesktopRestartSession.require_capture_allowed(self.main_window)
        except DesktopRestartError:
            return False
        return True

    def request(self) -> None:
        """Capture and arm relaunch before deferring the old UI's normal close."""
        app_name = Application.active().display_name
        restart = self.capture(purpose=DesktopRestartPurpose.SESSION)
        try:
            if not restart.start():
                raise DesktopRestartError(
                    f"{app_name} could not launch its session restart."
                )
        except Exception:
            restart.discard()
            raise
        # Let the action callback publish its outcome before retiring the bridge.
        QTimer.singleShot(0, self.main_window.close)


@dataclass(frozen=True, slots=True)
class DesktopSessionRestart:
    """Captured UI session plus its validated relaunch environment."""

    runtime: DesktopRestartEnvironment
    session: DesktopRestartSession

    def discard(self) -> None:
        self.session.discard()

    def start(self, *, parent_pid: int | None = None) -> bool:
        app_name = Application.active().display_name
        if not self.session.is_complete:
            raise DesktopRestartError(
                f"The saved {app_name} restart session is incomplete."
            )
        worker_file = restart_worker_module.__file__
        worker = Path(worker_file).resolve() if worker_file else Path()
        if not worker.is_file():
            raise DesktopRestartError(
                f"The {app_name} restart worker is unavailable."
            )

        restart_spec = BackgroundProcessLaunchPolicy.current(detached=True).resolve()
        restart_arguments = (
            *self.runtime.restart_arguments,
            UPDATE_SESSION_ARGUMENT,
            str(self.session.directory),
        )
        arguments = [
            "--creationflags",
            str(restart_spec.creationflags),
            *(f"--restart-argument={argument}" for argument in restart_arguments),
        ]
        if restart_spec.start_new_session:
            arguments.append("--start-new-session")
        return self.runtime.launch_detached_worker(
            worker, arguments, parent_pid=parent_pid
        )
