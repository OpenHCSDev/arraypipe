"""Domainless desktop session capture, restoration, and restart environment."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Self
from uuid import uuid4

from formbridge.selection import AllItems
from objectstate.object_state import ObjectStateRegistry
from python_introspect import dataclass_from_mapping, to_jsonable
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy

from arraypipe.application import Application
from arraypipe.qt.services.service_adapter import PyQtServiceAdapter
from arraypipe.session.code_document import DatasetManagerOrchestratorCodePayload
from arraypipe.session.dataset_document import (
    AllDatasetDocumentScope,
    apply_dataset_document,
    render_dataset_document,
)

_SESSION_DOCUMENT_NAME = "session.py"
_HISTORY_DOCUMENT_NAME = "objectstate-history.objectstate"
_UPDATE_ERROR_NAME = "update-error.txt"
_SESSION_PURPOSE_NAME = "restart-purpose.txt"
_SESSION_UI_STATE_NAME = "ui-state.json"
UPDATE_SESSION_ARGUMENT = "--restore-update-session"


class DesktopRestartError(RuntimeError):
    """Raised when a desktop restart or session capture cannot safely proceed."""


class DesktopRestartPurpose(Enum):
    """User-facing purpose that owns one captured desktop restart."""

    SESSION = (
        "session",
        "{app} restarted and restored the working session and edit history.",
        False,
    )
    UPDATE = (
        "update",
        "{app} updated successfully and restored the working session and edit history.",
        True,
    )
    ZMQ_VERSION = (
        "zmq_version",
        (
            "{app} restarted with a matching execution server and restored the "
            "working session and edit history."
        ),
        False,
    )

    _message_template: str
    requires_update_assets: bool

    def __new__(
        cls,
        value: str,
        message_template: str,
        requires_update_assets: bool,
    ):
        member = object.__new__(cls)
        member._value_ = value
        member._message_template = message_template
        member.requires_update_assets = requires_update_assets
        return member

    @property
    def success_message(self) -> str:
        return self._message_template.format(app=Application.active().display_name)


def without_update_session_arguments(arguments: list[str]) -> tuple[str, ...]:
    """Remove updater-owned restore arguments before a successive restart."""
    sanitized: list[str] = []
    position = 0
    assignment_prefix = f"{UPDATE_SESSION_ARGUMENT}="
    while position < len(arguments):
        argument = arguments[position]
        if argument == UPDATE_SESSION_ARGUMENT:
            position += 2
            continue
        if argument.startswith(assignment_prefix):
            position += 1
            continue
        sanitized.append(argument)
        position += 1
    return tuple(sanitized)


@dataclass(frozen=True, slots=True)
class DesktopRestartEnvironment:
    """Current interpreter and executable declarations needed for a relaunch."""

    worker_python_executable: Path
    restart_executable: Path
    restart_arguments: tuple[str, ...]

    @classmethod
    def current(cls) -> DesktopRestartEnvironment:
        python_executable = Path(sys.executable).absolute()
        environment_root = Path(sys.prefix).resolve()
        worker_python_executable = Path(sys._base_executable).resolve()
        if not python_executable.is_file():
            raise DesktopRestartError(
                f"The running Python executable is unavailable: {python_executable}"
            )
        if not worker_python_executable.is_file():
            worker_python_executable = python_executable

        restart_arguments = without_update_session_arguments(sys.argv[1:])
        active_app = Application.active()
        raw_stable_restart = os.environ.get(
            active_app.desktop_restart_executable_variable()
        )
        if raw_stable_restart is not None:
            stable_restart = Path(raw_stable_restart).expanduser()
            if not stable_restart.is_absolute():
                raise DesktopRestartError(
                    "The native installer launcher supplied a relative restart "
                    "executable. Re-run the official installer to repair this "
                    "installation."
                )
            if not stable_restart.is_file():
                raise DesktopRestartError(
                    "The native installer restart executable is unavailable. "
                    "Re-run the official installer to repair this installation: "
                    f"{stable_restart}"
                )
            restart_executable = stable_restart
        else:
            invoked_path = Path(sys.argv[0]).expanduser()
            if invoked_path.is_file() and invoked_path.resolve().is_relative_to(
                environment_root
            ):
                restart_executable = invoked_path.resolve()
            else:
                restart_executable = python_executable
                restart_arguments = (
                    "-m",
                    active_app.gui_module(),
                    *restart_arguments,
                )
        return cls(
            worker_python_executable=worker_python_executable,
            restart_executable=restart_executable,
            restart_arguments=restart_arguments,
        )

    def launch_detached_worker(
        self,
        worker: Path,
        extra_arguments: Sequence[str],
        *,
        parent_pid: int | None = None,
    ) -> bool:
        """Spawn a detached isolated Python worker bound to this restart environment."""
        policy = BackgroundProcessLaunchPolicy.current(detached=True)
        command = [
            policy.python_executable(str(self.worker_python_executable)),
            "-I",
            str(worker),
            "--parent-pid",
            str(os.getpid() if parent_pid is None else parent_pid),
            "--restart-executable",
            str(self.restart_executable),
            *extra_arguments,
        ]
        try:
            subprocess.Popen(
                command,
                close_fds=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **policy.resolve().popen_arguments(),
            )
        except OSError:
            return False
        return True


@dataclass(frozen=True, slots=True)
class DesktopRestartUiState:
    """Typed non-declaration UI state preserved by a desktop restart."""

    selected_dataset_scope_id: str | None

    @classmethod
    def capture(cls, session) -> DesktopRestartUiState:
        return cls(selected_dataset_scope_id=session.current_scope_id or None)

    @classmethod
    def read(cls, path: Path) -> DesktopRestartUiState:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return dataclass_from_mapping(cls, payload)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise DesktopRestartError("Saved desktop UI state is invalid.") from error

    def write(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                to_jsonable(self),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    def restore(self, session, *, dataset_paths: tuple[str, ...]) -> None:
        """Reselect the saved dataset; the widgets render the session's selection."""
        selected_scope_id = self.selected_dataset_scope_id
        if selected_scope_id is None:
            return
        requested_paths = tuple(str(path) for path in dataset_paths)
        if selected_scope_id not in requested_paths:
            raise DesktopRestartError(
                "Saved dataset selection is absent from the restored document: "
                f"{selected_scope_id!r}."
            )
        if selected_scope_id not in session.dataset_scope_ids():
            raise DesktopRestartError(
                "Saved dataset selection was not materialized in the restored session: "
                f"{selected_scope_id!r}."
            )
        session.select((selected_scope_id,))


@dataclass(frozen=True, slots=True)
class DesktopRestartSession:
    """Dataset-manager source plus ObjectState history for one restart."""

    directory: Path

    @property
    def session_document(self) -> Path:
        return self.directory / _SESSION_DOCUMENT_NAME

    @property
    def history_document(self) -> Path:
        return self.directory / _HISTORY_DOCUMENT_NAME

    @property
    def update_error_document(self) -> Path:
        return self.directory / _UPDATE_ERROR_NAME

    @property
    def purpose_document(self) -> Path:
        return self.directory / _SESSION_PURPOSE_NAME

    @property
    def ui_state_document(self) -> Path:
        return self.directory / _SESSION_UI_STATE_NAME

    @property
    def purpose(self) -> DesktopRestartPurpose:
        if not self.purpose_document.is_file():
            return DesktopRestartPurpose.UPDATE
        return DesktopRestartPurpose(
            self.purpose_document.read_text(encoding="utf-8").strip()
        )

    @classmethod
    def pending(cls) -> Self:
        return cls(
            Application.active().xdg_paths().cache_dir() / "desktop-updates" / "pending"
        )

    @property
    def is_complete(self) -> bool:
        return self.session_document.is_file() and self.history_document.is_file()

    def write_update_assets(self, main_window) -> None:
        """Optional hook for subclasses that stage updater worker/theme assets."""
        del main_window

    @classmethod
    def require_capture_allowed(cls, main_window) -> None:
        """Admit capture only after all declaration-owning work has finished."""
        app_name = Application.active().display_name
        session = main_window.session
        if session.execution_state.busy:
            raise DesktopRestartError(
                f"Stop the active execution before restarting {app_name}."
            )
        try:
            session.require_definition_mutation_allowed()
        except RuntimeError as error:
            raise DesktopRestartError(str(error)) from error
        if cls.pending().directory.exists():
            raise DesktopRestartError(
                f"A saved {app_name} restart session is already pending. Restart "
                f"{app_name} to recover it before starting another restart."
            )

    @classmethod
    def capture(
        cls,
        main_window,
        *,
        purpose: DesktopRestartPurpose = DesktopRestartPurpose.UPDATE,
    ) -> Self:
        cls.require_capture_allowed(main_window)
        context = render_dataset_document(
            main_window.session,
            tuple(main_window.session.dataset_scope_ids()),
            selection_mode=AllItems,
        )
        session = cls.pending()
        session.directory.mkdir(parents=True)
        try:
            session.session_document.write_text(context.source, encoding="utf-8")
            ObjectStateRegistry.save_history_to_file(str(session.history_document))
            DesktopRestartUiState.capture(main_window.session).write(
                session.ui_state_document
            )
            session.purpose_document.write_text(purpose.value, encoding="utf-8")
            if purpose.requires_update_assets:
                session.write_update_assets(main_window)
            if not main_window.save_ui_config():
                app_name = Application.active().display_name
                raise DesktopRestartError(
                    f"{app_name} could not persist the current UI configuration."
                )
        except Exception:
            session.discard()
            raise
        return session

    def consume(self) -> ConsumedDesktopRestartSession:
        """Durably remove this session from automatic restore eligibility."""
        consumed = ConsumedDesktopRestartSession(
            self.directory.with_name(f"consumed-{uuid4().hex}")
        )
        self.directory.rename(consumed.directory)
        return consumed

    def discard(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)

    def present_restore_failure(
        self,
        dialog_service: PyQtServiceAdapter,
        error: BaseException,
    ) -> None:
        """Present recovery data owned by this failed restart session."""
        app_name = Application.active().display_name
        dialog_service.show_warning_dialog(
            f"{app_name} reopened, but could not restore the saved session. The "
            "recovery files were preserved at:\n\n"
            f"{self.directory}\n\n{type(error).__name__}: {error}",
            f"{app_name} Update Recovery",
        )


class DesktopRestartRestoreOutcomeABC(ABC):
    """Terminal restored-session outcome that owns its Qt presentation."""

    @classmethod
    def from_restoration(
        cls,
        purpose: DesktopRestartPurpose,
        update_error: str | None,
    ) -> DesktopRestartRestoreOutcomeABC:
        if update_error is None:
            return DesktopRestartSucceeded(purpose)
        return DesktopUpdateFailedAndRestored(update_error)

    @abstractmethod
    def present(self, dialog_service: PyQtServiceAdapter) -> None:
        """Present this terminal outcome through the window's dialog owner."""


@dataclass(frozen=True, slots=True)
class DesktopRestartSucceeded(DesktopRestartRestoreOutcomeABC):
    """A requested restart that completed and restored its session."""

    purpose: DesktopRestartPurpose

    def present(self, dialog_service: PyQtServiceAdapter) -> None:
        app_name = Application.active().display_name
        dialog_service.show_info_dialog(
            self.purpose.success_message,
            f"{app_name} Restart Complete",
        )


@dataclass(frozen=True, slots=True)
class DesktopUpdateFailedAndRestored(DesktopRestartRestoreOutcomeABC):
    """A failed desktop update whose pre-update session was restored."""

    error: str

    def present(self, dialog_service: PyQtServiceAdapter) -> None:
        app_name = Application.active().display_name
        dialog_service.show_warning_dialog(
            f"{app_name} reopened after the update failed and restored the saved "
            f"session.\n\n{self.error}",
            f"{app_name} Update Failed",
        )


@dataclass(frozen=True, slots=True)
class ConsumedDesktopRestartSession(DesktopRestartSession):
    """Restart data that is no longer eligible for automatic restore."""

    def _restore_declarations_and_history(self, session, payload) -> None:
        """Restore history around the captured declarations."""
        apply_dataset_document(session, payload, AllDatasetDocumentScope())
        ObjectStateRegistry.load_history_from_file(str(self.history_document))
        with ObjectStateRegistry.atomic_success("restore captured session declaration"):
            apply_dataset_document(session, payload, AllDatasetDocumentScope())

    def restore(self, main_window) -> DesktopRestartRestoreOutcomeABC:
        """Decode and restore declarations and history from the recovery copy."""
        if not self.is_complete:
            raise DesktopRestartError(
                f"The saved restart session is incomplete: {self.directory}"
            )
        payload = DatasetManagerOrchestratorCodePayload.from_source(
            self.session_document.read_text(encoding="utf-8")
        )
        purpose = self.purpose
        update_error = (
            self.update_error_document.read_text(encoding="utf-8").strip()
            if self.update_error_document.is_file()
            else None
        )
        session = main_window.session
        self._restore_declarations_and_history(session, payload)
        session.refresh()
        if self.ui_state_document.is_file():
            DesktopRestartUiState.read(self.ui_state_document).restore(
                session,
                dataset_paths=payload.dataset_paths,
            )
        main_window.time_travel_widget.refresh()
        outcome = DesktopRestartRestoreOutcomeABC.from_restoration(
            purpose,
            update_error,
        )
        self.discard()
        return outcome
