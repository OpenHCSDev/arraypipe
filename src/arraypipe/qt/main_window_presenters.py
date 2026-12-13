from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QDialog, QWidget
from arraypipe.agent.services.endpoint_function_catalog_service import ZMQFunctionCatalogService
from arraypipe.application import Application
from arraypipe.authoring.session.operations.application import (
    CheckForUpdates,
    ExitApplication,
    RestartApplication,
)
from arraypipe.qt.config import BaseUIConfig
from arraypipe.qt.services.service_adapter import PyQtServiceAdapter
from arraypipe.qt.services.window_config import WindowSpec
from arraypipe.qt.session_rendering import GuiRenderer, OperationPresenter
from arraypipe.qt.widgets.pipeline_editor import PipelineEditorWidget
from arraypipe.qt.widgets.shared.zmq_server_manager import ZMQServerManagerWidget
from arraypipe.session.session import Session
from pyqt_reactive.services.system_monitor_actions import SystemMonitorExtraAction
from pyqt_reactive.widgets.system_monitor import SystemMonitorWidget

from formbridge.contracts import AgentError


class MainWindowUiServices(PyQtServiceAdapter):
    """Qt services plus embedded-widget construction owned by the main window."""

    def __init__(
        self,
        main_window: QWidget,
        *,
        widget_gui_config: BaseUIConfig,
        function_catalog_service: ZMQFunctionCatalogService,
        dataset_manager_class: type[QWidget],
    ) -> None:
        super().__init__(main_window)
        self.widget_gui_config = widget_gui_config
        self.function_catalog_service = function_catalog_service
        self._dataset_manager_class = dataset_manager_class

    def create_window(self, spec: WindowSpec) -> QDialog:
        return spec.window_class(self.main_window, self)

    def create_system_monitor_widget(
        self,
        *,
        extra_actions: Sequence[SystemMonitorExtraAction] = (),
    ) -> SystemMonitorWidget:
        return SystemMonitorWidget(
            config=self.widget_gui_config.performance_monitor,
            extra_actions=extra_actions,
        )

    def create_dataset_manager_widget(self, session: Session) -> QWidget:
        return self._dataset_manager_class(
            self,
            session,
            self.get_current_color_scheme(),
            gui_config=self.widget_gui_config,
        )

    def create_zmq_server_manager_widget(
        self,
        ports_to_scan: list[int],
    ) -> ZMQServerManagerWidget:
        return ZMQServerManagerWidget(
            ports_to_scan=ports_to_scan,
            title="ZMQ Servers",
            color_scheme=self.get_current_color_scheme(),
            config=self.widget_gui_config.zmq,
            progress_config=self.widget_gui_config.progress,
        )

    def create_pipeline_editor_widget(self, session: Session) -> PipelineEditorWidget:
        return PipelineEditorWidget(
            self,
            session,
            self.get_current_color_scheme(),
        )


class CheckForUpdatesPresenter(OperationPresenter):
    operation = CheckForUpdates

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        renderer.main_window.check_for_updates()

    def unavailable_reason(self, renderer: GuiRenderer, request) -> AgentError | None:
        del request
        if not renderer.main_window.desktop_update_service.is_configured:
            app_name = Application.active().display_name
            return AgentError(
                code="updates_not_configured",
                message=f"{app_name} does not configure an official release repository.",
            )
        if renderer.main_window.check_for_updates_action.isEnabled():
            return None
        app_name = Application.active().display_name
        return AgentError(
            code="update_check_in_progress",
            message=f"A {app_name} update check is already in progress.",
        )


class RestartApplicationPresenter(OperationPresenter):
    operation = RestartApplication

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        renderer.main_window.restart_session()

    def unavailable_reason(self, renderer: GuiRenderer, request) -> AgentError | None:
        del request
        if renderer.main_window.session_restart_available():
            return None
        return AgentError(
            code="session_restart_unavailable",
            message=(
                "Finish dataset initialization, compilation and execution, and "
                "recover any pending restart first."
            ),
        )


class ExitApplicationPresenter(OperationPresenter):
    operation = ExitApplication

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        renderer.main_window.exit_action.trigger()

    def unavailable_reason(self, renderer: GuiRenderer, request) -> AgentError | None:
        del request
        if renderer.main_window.exit_action.isEnabled():
            return None
        app_name = Application.active().display_name
        return AgentError(
            code="application_exit_unavailable",
            message=f"The {app_name} Exit action is not currently available.",
        )
