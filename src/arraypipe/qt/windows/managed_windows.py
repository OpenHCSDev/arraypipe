"""Domainless managed floating window implementations for ArrayPipe desktop apps."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pyqt_reactive.widgets.log_viewer import LogViewerWindow
from PySide6.QtWidgets import QDialog, QVBoxLayout, QWidget

from arraypipe.application import Application
from arraypipe.authoring.ui_identities import (
    DatasetListWidgetIdentity,
    LogViewerWindowIdentity,
    PipelineEditorWidgetIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.qt.widgets.pipeline_editor import PipelineEditorWidget
from arraypipe.qt.widgets.shared.zmq_server_manager import ZMQServerManagerWidget


class ManagedChildCleanupWindow(QDialog):
    """Close a composed child through its declared cleanup lifecycle."""

    widget: QWidget

    def closeEvent(self, event) -> None:
        self.widget.cleanup()
        super().closeEvent(event)


class DatasetManagerWindow(ManagedChildCleanupWindow):
    """A floating dataset list rendering the main window's session."""

    manager_widget_class: ClassVar[type[QWidget]] = ArrayPipeDatasetManagerWidget

    def __init__(self, main_window, service_adapter):
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setWindowTitle(DatasetListWidgetIdentity.require_title())
        self.setModal(False)
        self.resize(600, 400)

        layout = QVBoxLayout(self)
        self.widget = self._build_manager_widget(main_window, service_adapter)
        layout.addWidget(self.widget)

    def _build_manager_widget(self, main_window, service_adapter) -> QWidget:
        return self.manager_widget_class(
            service_adapter,
            main_window.session,
            service_adapter.get_current_color_scheme(),
            gui_config=service_adapter.widget_gui_config,
        )


class PipelineEditorWindow(QDialog):
    """A floating pipeline editor rendering the main window's session."""

    def __init__(self, main_window, service_adapter):
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setWindowTitle(PipelineEditorWidgetIdentity.require_title())
        self.setModal(False)
        self.resize(800, 600)

        layout = QVBoxLayout(self)
        self.widget = PipelineEditorWidget(
            self.service_adapter,
            main_window.session,
            self.service_adapter.get_current_color_scheme(),
        )
        layout.addWidget(self.widget)


class LogViewerWindowWrapper(ManagedChildCleanupWindow):
    """A floating log viewer wrapping pyqt-reactive's LogViewerWindow."""

    def __init__(self, main_window, service_adapter):
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setWindowTitle(LogViewerWindowIdentity.require_title())
        self.setModal(False)
        self.resize(900, 700)

        layout = QVBoxLayout(self)
        self.widget = LogViewerWindow(
            self.main_window.file_manager,
            self.service_adapter,
        )
        layout.addWidget(self.widget)

    def switch_to_log(self, log_file_path: Path) -> None:
        """Display one server log through the wrapped log-viewer owner."""
        self.widget.switch_to_log(log_file_path)


class ZMQServerManagerWindow(ManagedChildCleanupWindow):
    """A floating ZMQ server manager bound to the main window's UI config."""

    window_widget_title: ClassVar[str | None] = None

    def __init__(self, main_window, service_adapter):
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setWindowTitle(ZmqServerManagerWindowIdentity.require_title())
        self.setModal(False)
        self.resize(600, 400)

        layout = QVBoxLayout(self)
        title = (
            self.window_widget_title
            if self.window_widget_title is not None
            else f"{Application.active().display_name} ZMQ Servers"
        )
        self.widget = ZMQServerManagerWidget(
            ports_to_scan=self.main_window.zmq_server_manager_ports_to_scan(),
            title=title,
            color_scheme=self.service_adapter.get_current_color_scheme(),
            config=self.main_window.runtime_context.ui_config.zmq,
            progress_config=self.main_window.runtime_context.ui_config.progress,
        )
        self.main_window.ui_config_changed.connect(self._apply_ui_config)
        layout.addWidget(self.widget)
        self.widget.log_file_opened.connect(self.main_window._open_log_file_in_viewer)

    def _apply_ui_config(self, config) -> None:
        self.widget.set_zmq_config(
            config.zmq,
            self.main_window.zmq_server_manager_ports_to_scan(),
        )
        self.widget.set_progress_config(config.progress)
