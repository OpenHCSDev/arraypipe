"""Domainless managed floating window implementations for ArrayPipe desktop apps."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from formbridge.bridge.identities import UiStableWindowIdentityDeclaration
from pyqt_reactive.services.window_manager import WindowManager
from pyqt_reactive.widgets.log_viewer import LogViewerWindow
from PySide6.QtWidgets import QDialog, QVBoxLayout, QWidget

from arraypipe.application import Application
from arraypipe.authoring.ui_identities import (
    DatasetBrowserWindowIdentity,
    DatasetListWidgetIdentity,
    LogViewerWindowIdentity,
    PipelineEditorWidgetIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.qt.widgets.dataset_browser import DatasetBrowserWidget
from arraypipe.qt.widgets.dataset_browser_model import NoDataset, OrchestratorDataset
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.qt.widgets.pipeline_editor import PipelineEditorWidget
from arraypipe.qt.widgets.shared.zmq_server_manager import ZMQServerManagerWidget


class ManagedFloatingWindow(QDialog):
    """Non-modal floating window wrapping one composed child widget."""

    window_identity: ClassVar[type[UiStableWindowIdentityDeclaration]]
    default_size: ClassVar[tuple[int, int]] = (600, 400)
    widget: QWidget

    def __init__(self, main_window, service_adapter):
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setWindowTitle(self.window_identity.require_title())
        self.setModal(False)
        self.resize(*self.default_size)

        layout = QVBoxLayout(self)
        self.widget = self._build_widget()
        layout.addWidget(self.widget)
        self._after_widget_mounted()

    def _build_widget(self) -> QWidget:
        raise NotImplementedError

    def _after_widget_mounted(self) -> None:
        pass


class ManagedChildCleanupWindow(ManagedFloatingWindow):
    """Close a composed child through its declared cleanup lifecycle."""

    def closeEvent(self, event) -> None:
        self.widget.cleanup()
        super().closeEvent(event)


class UiConfigListeningWindow(ManagedChildCleanupWindow):
    """Floating window that subscribes to main-window UI config updates."""

    def _after_widget_mounted(self) -> None:
        self.main_window.ui_config_changed.connect(self._apply_ui_config)
        self._after_ui_config_connected()

    def _apply_ui_config(self, config) -> None:
        raise NotImplementedError

    def _after_ui_config_connected(self) -> None:
        pass


class DatasetManagerWindow(ManagedChildCleanupWindow):
    """A floating dataset list rendering the main window's session."""

    window_identity = DatasetListWidgetIdentity
    default_size = (600, 400)
    manager_widget_class: ClassVar[type[QWidget]] = ArrayPipeDatasetManagerWidget

    def _build_widget(self) -> QWidget:
        return self._build_manager_widget(self.main_window, self.service_adapter)

    def _build_manager_widget(self, main_window, service_adapter) -> QWidget:
        return self.manager_widget_class(
            service_adapter,
            main_window.session,
            service_adapter.get_current_color_scheme(),
            gui_config=service_adapter.widget_gui_config,
        )


class PipelineEditorWindow(ManagedFloatingWindow):
    """A floating pipeline editor rendering the main window's session."""

    window_identity = PipelineEditorWidgetIdentity
    default_size = (800, 600)

    def _build_widget(self) -> QWidget:
        return PipelineEditorWidget(
            self.service_adapter,
            self.main_window.session,
            self.service_adapter.get_current_color_scheme(),
        )


class LogViewerWindowWrapper(ManagedChildCleanupWindow):
    """A floating log viewer wrapping pyqt-reactive's LogViewerWindow."""

    window_identity = LogViewerWindowIdentity
    default_size = (900, 700)

    def _build_widget(self) -> QWidget:
        return LogViewerWindow(
            self.main_window.file_manager,
            self.service_adapter,
        )

    def switch_to_log(self, log_file_path: Path) -> None:
        """Display one server log through the wrapped log-viewer owner."""
        self.widget.switch_to_log(log_file_path)


class ZMQServerManagerWindow(UiConfigListeningWindow):
    """A floating ZMQ server manager bound to the main window's UI config."""

    window_identity = ZmqServerManagerWindowIdentity
    default_size = (600, 400)
    window_widget_title: ClassVar[str | None] = None

    def _build_widget(self) -> QWidget:
        title = (
            self.window_widget_title
            if self.window_widget_title is not None
            else f"{Application.active().display_name} ZMQ Servers"
        )
        return ZMQServerManagerWidget(
            ports_to_scan=self.main_window.zmq_server_manager_ports_to_scan(),
            title=title,
            color_scheme=self.service_adapter.get_current_color_scheme(),
            config=self.main_window.runtime_context.ui_config.zmq,
            progress_config=self.main_window.runtime_context.ui_config.progress,
        )

    def _after_ui_config_connected(self) -> None:
        self.widget.log_file_opened.connect(self.main_window._open_log_file_in_viewer)

    def _apply_ui_config(self, config) -> None:
        self.widget.set_zmq_config(
            config.zmq,
            self.main_window.zmq_server_manager_ports_to_scan(),
        )
        self.widget.set_progress_config(config.progress)


class DatasetBrowserWindow(UiConfigListeningWindow):
    """Floating dataset file browser synchronized with the dataset manager."""

    window_identity: ClassVar[type[UiStableWindowIdentityDeclaration]] = (
        DatasetBrowserWindowIdentity
    )
    default_size = (900, 600)

    def _build_widget(self) -> QWidget:
        return DatasetBrowserWidget(
            NoDataset(),
            color_scheme=self.service_adapter.get_current_color_scheme(),
            zmq_config=self.main_window.runtime_context.ui_config.zmq,
            progress_config=self.main_window.runtime_context.ui_config.progress,
        )

    def _apply_ui_config(self, config) -> None:
        self.widget.set_ui_config(
            zmq_config=config.zmq,
            progress_config=config.progress,
        )

    def _after_ui_config_connected(self) -> None:
        self._setup_connections()

    def _setup_connections(self) -> None:
        manager_widgets = [self.main_window.embedded_widgets.require_dataset_manager()]

        manager_window = WindowManager._scoped_windows.get(
            DatasetListWidgetIdentity.require_value()
        )
        if manager_window is not None and manager_window.widget not in manager_widgets:
            manager_widgets.append(manager_window.widget)

        for manager_widget in manager_widgets:
            manager_widget.dataset_selected.connect(
                lambda _dataset_path=None, manager_widget=manager_widget: (
                    self._update_orchestrator(manager_widget)
                )
            )
            self._update_orchestrator(manager_widget)

    def _update_orchestrator(self, manager_widget) -> None:
        orchestrator = manager_widget._get_current_orchestrator()
        if orchestrator:
            self.widget.set_dataset(
                OrchestratorDataset.scoped_to_dataset(
                    orchestrator,
                    browser_scope_segment=self.window_identity.require_value(),
                )
            )
