"""Presentation and workflow for endpoint version mismatches."""

from __future__ import annotations

from collections.abc import Callable

from formbridge.services.async_operation_executor import (
    AsyncOperationExecutorClosedError,
)
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMessageBox, QWidget
from zmqruntime import EndpointApplicationCompatibility

from arraypipe.application import Application
from arraypipe.desktop.restart import DesktopSessionRestart, DesktopWindowRestart
from arraypipe.desktop.restart_session import DesktopRestartError
from arraypipe.execution.manager_execution_state import ManagerExecutionState
from arraypipe.qt.services.service_adapter import PyQtServiceAdapter
from arraypipe.session.execution_client import ZMQClientService


class ZMQVersionRestartDialogPresenter:
    """Present the decision required by one endpoint version mismatch."""

    def __init__(self, dialog_service: PyQtServiceAdapter) -> None:
        self._dialog_service = dialog_service

    def confirm_restart(
        self,
        compatibility: EndpointApplicationCompatibility,
    ) -> bool:
        app_name = Application.active().display_name
        response = QMessageBox.StandardButton(
            self._dialog_service.create_message_box(
                icon=QMessageBox.Icon.Warning,
                title=f"{app_name} Version Mismatch",
                text=(
                    f"This {app_name} UI is version {compatibility.expected.version}, "
                    "but the connected execution server reports "
                    f"{compatibility.observed_version_label}.\n\n"
                    f"Restart the execution server and {app_name} with the UI version? "
                    "The current session and edit history will be restored."
                ),
                buttons=(
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
                ),
                default_button=QMessageBox.StandardButton.Yes,
            ).exec()
        )
        return response == QMessageBox.StandardButton.Yes

    def show_failure(self, message: str) -> None:
        app_name = Application.active().display_name
        self._dialog_service.create_message_box(
            icon=QMessageBox.Icon.Warning,
            title=f"{app_name} Version Restart",
            text=message,
            buttons=QMessageBox.StandardButton.Ok,
            default_button=QMessageBox.StandardButton.Ok,
        ).exec()


class ZMQVersionRestartWorkflow(QObject):
    """Own the complete state-preserving response to endpoint incompatibility."""

    replacement_completed = Signal()
    replacement_failed = Signal(str)

    def __init__(
        self,
        *,
        main_window: QWidget,
        client_service: ZMQClientService,
        execution_state: Callable[[], ManagerExecutionState],
        execute_async: Callable[..., object],
        publish_status: Callable[[str], None],
        presenter: ZMQVersionRestartDialogPresenter,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._client_service = client_service
        self._execution_state = execution_state
        self._execute_async = execute_async
        self._publish_status = publish_status
        self._presenter = presenter
        self._pending_session: DesktopSessionRestart | None = None
        self._deferred_compatibility: EndpointApplicationCompatibility | None = None
        self.replacement_completed.connect(self._complete)
        self.replacement_failed.connect(self._fail)

    def observe_compatibility(
        self,
        compatibility: EndpointApplicationCompatibility,
    ) -> None:
        """Admit a match or begin exactly one user-approved replacement."""
        if compatibility.matches:
            self._deferred_compatibility = None
            return
        if self._pending_session is not None:
            return
        if self._execution_state().busy:
            self._deferred_compatibility = compatibility
            self._publish_status(
                "ZMQ version replacement will be offered after the current "
                "operation finishes"
            )
            return
        self._deferred_compatibility = None
        if not self._presenter.confirm_restart(compatibility):
            return
        try:
            self._pending_session = DesktopWindowRestart(self._main_window).capture()
        except (DesktopRestartError, OSError, RuntimeError) as error:
            app_name = Application.active().display_name
            self._presenter.show_failure(
                f"{app_name} could not save the current session for restart.\n\n{error}"
            )
            return
        self._publish_status("Replacing the mismatched ZMQ execution server…")
        try:
            self._execute_async(self._replace_endpoint, compatibility)
        except AsyncOperationExecutorClosedError as error:
            self._fail(str(error))

    def observe_execution_state(self, state: ManagerExecutionState) -> None:
        """Resume a deferred replacement after the batch owner becomes idle."""
        if state.busy or self._deferred_compatibility is None:
            return
        compatibility = self._deferred_compatibility
        self._deferred_compatibility = None
        self.observe_compatibility(compatibility)

    async def _replace_endpoint(
        self,
        compatibility: EndpointApplicationCompatibility,
    ) -> None:
        try:
            await self._client_service.restart_endpoint(
                expected_compatibility=compatibility,
                persistent=True,
            )
        except (ExceptionGroup, OSError, RuntimeError) as error:
            self.replacement_failed.emit(str(error))
        else:
            self.replacement_completed.emit()

    def _take_pending_session(self) -> DesktopSessionRestart | None:
        session = self._pending_session
        self._pending_session = None
        return session

    def _complete(self) -> None:
        app_name = Application.active().display_name
        session = self._take_pending_session()
        if session is None:
            return
        restart_started = False
        try:
            restart_started = session.start()
        except DesktopRestartError as error:
            failure_detail = f"\n\n{error}"
        else:
            failure_detail = ""
        if restart_started:
            self._publish_status(f"ZMQ server matched; restarting {app_name}…")
            self._main_window.close()
            return
        session.discard()
        self._presenter.show_failure(
            f"The matching ZMQ server started, but {app_name} could not launch its "
            "session restart. The current application remains open."
            f"{failure_detail}"
        )

    def _fail(self, message: str) -> None:
        app_name = Application.active().display_name
        session = self._take_pending_session()
        if session is not None:
            session.discard()
        self._publish_status("ZMQ server restart failed")
        self._presenter.show_failure(
            f"{app_name} could not replace the mismatched ZMQ server. The current "
            f"application and session remain open.\n\n{message}"
        )
