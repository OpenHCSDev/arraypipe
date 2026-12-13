"""Domainless PySide6 main window base for ArrayPipe desktop applications."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from polystore.base import storage_registry
from polystore.filemanager import FileManager
from pyqt_reactive.animation import WindowFlashOverlay
from pyqt_reactive.services.application_shortcuts import ShortcutLifecycle
from pyqt_reactive.services.system_monitor_actions import SystemMonitorExtraAction
from pyqt_reactive.services.window_manager import WindowManager
from pyqt_reactive.widgets.shared.dock_layout import DockLayoutStore, DockPane
from pyqt_reactive.widgets.status_indicator import StatusIndicator, StatusState
from pyqt_reactive.widgets.time_travel import TimeTravelCommands, TimeTravelWidget
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QKeySequence, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QMenu,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.authoring.ui_identities import (
    DatasetListWidgetIdentity,
    KnowledgeBaseWindowIdentity,
    MainWindowWidgetIdentity,
    PipelineEditorWidgetIdentity,
    SystemMonitorWindowIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.desktop.update import (
    DesktopUpdateDialogPresenter,
    DesktopUpdateService,
)
from arraypipe.desktop.zmq_version_restart import (
    ZMQVersionRestartDialogPresenter,
    ZMQVersionRestartWorkflow,
)
from arraypipe.qt.config import QtGuiRuntimeContext
from arraypipe.qt.dialogs.custom_function_manager_dialog import (
    CustomFunctionManagerDialog,
)
from arraypipe.qt.main_window_lifecycle import ArrayPipeMainWindowLifecycle
from arraypipe.qt.services.embedded_code_documents import (
    EmbeddedCodeDocumentRegistrationABC,
)
from arraypipe.qt.services.main_window_workflows import (
    MainWindowEmbeddedWidgets,
    MainWindowLifecycleWorkflow,
    MainWindowUiBridgeLifecycle,
)
from arraypipe.qt.session_rendering import GuiRenderer, QtSessionEventRelay
from arraypipe.session.datasets import DATASET_LIST_SCOPE_ID

logger = logging.getLogger(__name__)


class ArrayPipeMainWindow(ArrayPipeMainWindowLifecycle):
    """Generic PySide6 main window hosting ArrayPipe docking workspaces.

    Applications subclass this window to declare their dataset-manager widget,
    ``BaseUIConfig`` subclass, ``Session`` subclass, UI bridge composition root,
    window specs/handlers, and domain-specific menu actions.
    """

    def __init__(
        self,
        *,
        runtime_context: QtGuiRuntimeContext,
        function_catalog_service: ZMQFunctionCatalogService,
    ) -> None:
        super().__init__()

        self.runtime_context = runtime_context
        self.function_catalog_service = function_catalog_service
        self.execution_services_prepared = None

        self.storage_registry = storage_registry
        self.file_manager = FileManager(self.storage_registry)

        main_window_services = self.ui_services_class(
            self,
            widget_gui_config=runtime_context.ui_config,
            function_catalog_service=function_catalog_service,
            dataset_manager_class=self.dataset_manager_class,
        )
        self.service_adapter = main_window_services
        self.zmq_version_restart_presenter = ZMQVersionRestartDialogPresenter(
            main_window_services,
        )
        self.desktop_update_service = DesktopUpdateService(self)
        self.desktop_update_presenter = DesktopUpdateDialogPresenter(
            main_window_services,
        )
        self.desktop_update_service.check_completed.connect(
            self._on_update_check_completed
        )
        self.desktop_update_service.check_failed.connect(self._on_update_check_failed)
        self._init_domain_services(main_window_services)

        self.session = self._create_session(main_window_services)
        self.session.attach_renderer(GuiRenderer(self))
        self._session_events = QtSessionEventRelay(self.session, parent=self)
        self._session_events.published.connect(
            lambda record: self.on_session_event(record.event)
        )

        self.embedded_widgets = MainWindowEmbeddedWidgets()
        self.dock_layout_store = DockLayoutStore.for_application(
            state_key="main_window/dock_layout_state",
            state_version=2,
        )
        self.floating_windows: dict[str, QWidget] = {}
        self.ui_bridge_lifecycle = MainWindowUiBridgeLifecycle()
        application = QApplication.instance()
        if application is None:
            raise RuntimeError(
                f"{type(self).__name__} requires an active QApplication."
            )
        self.shortcut_lifecycle = ShortcutLifecycle(application)

        self.window_specs = self._get_window_specs()

        self.setup_ui()
        self._apply_list_preview_config(runtime_context.ui_config)
        self.setup_menu_bar()
        self.setup_status_bar()
        self.zmq_version_restart_workflow = ZMQVersionRestartWorkflow(
            main_window=self,
            client_service=self.session.client,
            execution_state=lambda: self.session.execution_state,
            execute_async=self.service_adapter.execute_async_operation,
            publish_status=self.status_message.emit,
            presenter=self.zmq_version_restart_presenter,
        )
        self._init_post_status_bar_workflows()
        self.setup_connections()
        self.apply_initial_theme()

        logger.info(
            "%s PySide6 main window initialized (deferred initialization pending)",
            Application.active().display_name,
        )

    def _extra_system_monitor_actions(self) -> tuple[SystemMonitorExtraAction, ...]:
        """Optional hook to append domain-specific SystemMonitorWidget button actions."""
        return ()

    def _populate_view_menu_extras(self, view_menu: QMenu) -> None:
        """Optional hook to append domain-specific View menu actions."""
        del view_menu

    def _populate_tools_menu_extras(self, tools_menu: QMenu) -> None:
        """Optional hook to append domain-specific Tools menu actions."""
        del tools_menu

    def _populate_help_menu_extras(self, help_menu: QMenu) -> None:
        """Optional hook to append domain-specific Help menu actions."""
        del help_menu

    def deferred_initialization(self) -> None:
        """Initialize visible UI state before the authoritative ready paint."""
        if "log_viewer" in self.window_specs:
            self.show_window("log_viewer")
        self.show_default_windows()
        logger.info("Deferred UI initialization complete")

    def _create_window_factory(self, window_id: str) -> Callable[[], QDialog]:
        spec = self.window_specs[window_id]

        def factory() -> QDialog:
            return self.service_adapter.create_window(spec)

        return factory

    def show_window(self, window_id: str, hide_if_startup: bool = True) -> QWidget:
        """Show window using WindowManager."""
        factory = self._create_window_factory(window_id)
        window = WindowManager.show_or_focus(window_id, factory)
        spec = self.window_specs[window_id]
        spec.apply_startup_presentation(window, requested=hide_if_startup)
        self._ensure_flash_overlay(window)
        return window

    def setup_ui(self) -> None:
        """Compose the native Qt docking workspace."""
        self.setWindowTitle(MainWindowWidgetIdentity.require_title())
        self.setMinimumSize(1024, 768)
        self.resize(self.minimumSize())
        self.setWindowFlags(Qt.WindowType.Dialog)

        self.embedded_widgets.configure_host(self)
        self.setCorner(
            Qt.Corner.TopLeftCorner,
            Qt.DockWidgetArea.TopDockWidgetArea,
        )
        self.setCorner(
            Qt.Corner.TopRightCorner,
            Qt.DockWidgetArea.TopDockWidgetArea,
        )

        self.system_monitor = self.service_adapter.create_system_monitor_widget(
            extra_actions=self._extra_system_monitor_actions()
        )
        system_monitor_pane = DockPane.create(
            main_window=self,
            window_id=SystemMonitorWindowIdentity.require_value(),
            title=SystemMonitorWindowIdentity.require_title(),
            widget=self.system_monitor,
            manager_header=self.system_monitor.manager_header,
            docked_content_height=self.system_monitor.embedded_content_height,
        )
        self.system_monitor.embedded_content_height_changed.connect(
            system_monitor_pane.set_docked_content_height
        )
        self.embedded_widgets.register(system_monitor_pane)
        self.addDockWidget(
            Qt.DockWidgetArea.TopDockWidgetArea,
            system_monitor_pane.dock_widget,
        )

        self.system_monitor.show_global_config.connect(self.show_configuration)
        self.system_monitor.show_log_viewer.connect(self.show_log_viewer)
        self.system_monitor.show_custom_functions.connect(
            self._on_manage_custom_functions
        )

        self.dataset_manager_widget = (
            self.service_adapter.create_dataset_manager_widget(self.session)
        )
        dataset_manager_pane = DockPane.create(
            main_window=self,
            window_id=DatasetListWidgetIdentity.require_value(),
            title=DatasetListWidgetIdentity.require_title(),
            widget=self.dataset_manager_widget,
            manager_header=self.dataset_manager_widget.manager_header,
        )
        self.embedded_widgets.register(dataset_manager_pane)
        self.splitDockWidget(
            system_monitor_pane.dock_widget,
            dataset_manager_pane.dock_widget,
            Qt.Orientation.Vertical,
        )

        ports_to_scan = self.zmq_server_manager_ports_to_scan()
        self.zmq_manager_widget = self.service_adapter.create_zmq_server_manager_widget(
            ports_to_scan
        )
        self.zmq_manager_widget.log_file_opened.connect(self._open_log_file_in_viewer)
        self.session.bind_endpoint_observations(
            lambda: self.zmq_manager_widget.endpoint_snapshot
        )
        zmq_manager_pane = DockPane.create(
            main_window=self,
            window_id=ZmqServerManagerWindowIdentity.require_value(),
            title=ZmqServerManagerWindowIdentity.require_title(),
            widget=self.zmq_manager_widget,
            manager_header=self.zmq_manager_widget.manager_header,
            preferred_floating_size=QSize(960, 640),
        )
        self.embedded_widgets.register(zmq_manager_pane)

        self.pipeline_editor_widget = (
            self.service_adapter.create_pipeline_editor_widget(self.session)
        )
        pipeline_editor_pane = DockPane.create(
            main_window=self,
            window_id=PipelineEditorWidgetIdentity.require_value(),
            title=PipelineEditorWidgetIdentity.require_title(),
            widget=self.pipeline_editor_widget,
            manager_header=self.pipeline_editor_widget.manager_header,
        )
        self.embedded_widgets.register(pipeline_editor_pane)
        self.splitDockWidget(
            dataset_manager_pane.dock_widget,
            pipeline_editor_pane.dock_widget,
            Qt.Orientation.Horizontal,
        )
        self.splitDockWidget(
            dataset_manager_pane.dock_widget,
            zmq_manager_pane.dock_widget,
            Qt.Orientation.Vertical,
        )

        self.session.import_initialized_pipelines()
        self._register_embedded_code_document_windows()

        self.resizeDocks(
            [dataset_manager_pane.dock_widget, pipeline_editor_pane.dock_widget],
            [1, 1],
            Qt.Orientation.Horizontal,
        )
        system_monitor_height = max(
            1,
            system_monitor_pane.dock_widget.sizeHint().height(),
        )
        lower_workspace_height = max(
            system_monitor_height,
            self.height() - system_monitor_height,
        )
        self.resizeDocks(
            [
                system_monitor_pane.dock_widget,
                dataset_manager_pane.dock_widget,
                pipeline_editor_pane.dock_widget,
            ],
            [
                system_monitor_height,
                lower_workspace_height,
                lower_workspace_height,
            ],
            Qt.Orientation.Vertical,
        )
        self.resizeDocks(
            [dataset_manager_pane.dock_widget, zmq_manager_pane.dock_widget],
            [7, 3],
            Qt.Orientation.Vertical,
        )
        self.dock_layout_store.restore(self)
        self.embedded_widgets.ensure_all_visible()

    def _register_embedded_code_document_windows(self) -> None:
        """Register embedded widgets that expose shared code-mode documents."""
        EmbeddedCodeDocumentRegistrationABC.register_all_for_main_window(self)

    def apply_initial_theme(self) -> None:
        """Register for theme change notifications."""
        theme_manager = self.service_adapter.theme_manager
        theme_manager.register_theme_change_callback(self.on_theme_changed)
        logger.debug(
            "Registered for theme change notifications (theme already applied by ServiceAdapter)"
        )

    def on_theme_changed(self, color_scheme) -> None:
        del color_scheme
        logger.debug("Main window received theme change notification")

    def _ensure_flash_overlay(self, window: QWidget) -> None:
        WindowFlashOverlay.get_for_window(window)

    def show_default_windows(self) -> None:
        """Ensure all embedded dock widgets are visible."""
        self.embedded_widgets.ensure_all_visible()

    def show_dataset_manager(self) -> None:
        """Show dataset manager widget if not already visible."""
        self.embedded_widgets.show_dataset_manager()

    def show_pipeline_editor(self) -> None:
        """Show pipeline editor widget if not already visible."""
        self.embedded_widgets.show_pipeline_editor()

    def show_zmq_server_manager(self) -> None:
        """Show ZMQ server manager widget if not already visible."""
        self.embedded_widgets.show_zmq_manager()

    def show_system_monitor(self) -> None:
        """Show the system monitor pane if it was closed."""
        self.embedded_widgets.show_system_monitor()

    def show_log_viewer(self) -> QWidget:
        """Show log viewer window."""
        return self.show_window("log_viewer", hide_if_startup=False)

    def _open_log_file_in_viewer(self, log_file_path: str) -> None:
        window = self.show_log_viewer()
        window.switch_to_log(Path(log_file_path))
        logger.info("Switched log viewer to: %s", log_file_path)

    def setup_menu_bar(self) -> None:
        """Setup application menu bar."""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")

        load_action = QAction("&Load…", self)
        load_action.setShortcut(QKeySequence.StandardKey.Open)
        load_action.triggered.connect(self.load_orchestrator_configuration)
        file_menu.addAction(load_action)

        save_action = QAction("&Save…", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.save_orchestrator_configuration)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        self.exit_action = QAction("E&xit", self)
        self.exit_action.triggered.connect(self.close)
        file_menu.addAction(self.exit_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.quit_app,
            self.exit_action,
        )

        view_menu = menubar.addMenu("&View")

        system_monitor_action = QAction("&System Monitor", self)
        system_monitor_action.triggered.connect(self.show_system_monitor)
        view_menu.addAction(system_monitor_action)

        dataset_action = QAction(f"&{DatasetListWidgetIdentity.require_title()}", self)
        dataset_action.triggered.connect(self.show_dataset_manager)
        view_menu.addAction(dataset_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_dataset_manager,
            dataset_action,
        )

        pipeline_action = QAction("Pipeline &Editor", self)
        pipeline_action.triggered.connect(self.show_pipeline_editor)
        view_menu.addAction(pipeline_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_pipeline_editor,
            pipeline_action,
        )

        log_action = QAction("&Log Viewer", self)
        log_action.triggered.connect(self.show_log_viewer)
        view_menu.addAction(log_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_log_viewer,
            log_action,
        )

        zmq_server_action = QAction("&ZMQ Server Manager", self)
        zmq_server_action.triggered.connect(self.show_zmq_server_manager)
        view_menu.addAction(zmq_server_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_zmq_server_manager,
            zmq_server_action,
        )

        config_action = QAction("&Global Configuration", self)
        config_action.triggered.connect(self.show_configuration)
        view_menu.addAction(config_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_configuration,
            config_action,
        )

        self._populate_view_menu_extras(view_menu)
        view_menu.addSeparator()

        tools_menu = menubar.addMenu("&Tools")
        custom_functions_menu = tools_menu.addMenu("&Custom Functions")

        create_function_action = QAction("&Create New Function...", self)
        create_function_action.triggered.connect(self._on_create_custom_function)
        custom_functions_menu.addAction(create_function_action)

        manage_functions_action = QAction("&Manage Functions...", self)
        manage_functions_action.triggered.connect(self._on_manage_custom_functions)
        custom_functions_menu.addAction(manage_functions_action)

        self._populate_tools_menu_extras(tools_menu)

        help_menu = menubar.addMenu("&Help")
        help_action = QAction("&Knowledge Base", self)
        help_action.triggered.connect(self.show_help)
        help_menu.addAction(help_action)
        self.shortcut_lifecycle.bind_menu_action(
            lambda config: config.show_help,
            help_action,
        )

        help_menu.addSeparator()

        self.check_for_updates_action = QAction("Check for &Updates…", self)
        self.check_for_updates_action.triggered.connect(self.check_for_updates)
        self.check_for_updates_action.setEnabled(
            self.desktop_update_service.is_configured
        )
        help_menu.addAction(self.check_for_updates_action)

        help_menu.addSeparator()

        about_action = QAction(f"&About {Application.active().display_name}", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        self._populate_help_menu_extras(help_menu)

    def setup_status_bar(self) -> None:
        """Setup application status bar with time-travel, status text, ZMQ indicator, and progress."""
        self.status_bar = self.statusBar()
        color_scheme = self.service_adapter.get_current_color_scheme()

        self.bottom_control_panel = QWidget(self)
        bottom_control_layout = QVBoxLayout(self.bottom_control_panel)
        bottom_control_layout.setContentsMargins(0, 0, 0, 0)
        bottom_control_layout.setSpacing(1)

        time_travel_commands = TimeTravelCommands(
            refresh=lambda: self.time_travel_widget.refresh(),
            before_restore=self.session.require_definition_mutation_allowed,
            hidden_scopes=frozenset({"", DATASET_LIST_SCOPE_ID}),
        )
        self.time_travel_widget = TimeTravelWidget(
            color_scheme=color_scheme,
            commands=time_travel_commands,
        )
        bottom_control_layout.addWidget(self.time_travel_widget)
        self.status_bar.addWidget(self.bottom_control_panel, 1)

        self._status_message_label = QLabel("", self)
        self._status_message_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._status_message_label.setMaximumWidth(360)
        self._status_message_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Preferred,
        )
        self.status_bar.addPermanentWidget(self._status_message_label)

        self._zmq_status_indicator = StatusIndicator(
            check_fn=None,
            color_scheme=color_scheme,
            show_refresh=False,
            parent=self,
        )
        self._zmq_status_indicator.set_state(
            StatusState.DISCONNECTED,
            "ZMQ: Not connected",
        )
        self._zmq_status_indicator.setToolTip(
            "The configured execution endpoint has not been observed"
        )
        self.status_bar.addPermanentWidget(self._zmq_status_indicator)

        self._status_progress_bar = QProgressBar()
        self._status_progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self._status_progress_bar)

        self.status_message.connect(self._status_message_label.setText)

        self.lifecycle_workflow = MainWindowLifecycleWorkflow(
            main_window=self,
            embedded_widgets=self.embedded_widgets,
            floating_windows=self.floating_windows,
            status_progress_bar=self._status_progress_bar,
            ui_bridge_lifecycle=self.ui_bridge_lifecycle,
            ui_services=self.service_adapter,
        )

    def setup_connections(self) -> None:
        """Setup signal/slot connections and lifecycle registrations."""
        self.config_changed.connect(self.on_config_changed)
        self._connect_zmq_lifecycle()
        self.service_adapter.set_global_config(self.pipeline_runtime_config)
        self._connect_object_state_lifecycle()
        self._register_window_handlers()
        self._setup_global_shortcuts()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._log_window_size("shown")

    def _log_window_size(self, context: str) -> None:
        size = self.size()
        logger.info(
            "Main window %s size=%dx%d pos=%d,%d",
            context,
            size.width(),
            size.height(),
            self.x(),
            self.y(),
        )

    def show_help(self) -> None:
        """Open the source-backed application knowledge browser."""
        self.show_window(
            KnowledgeBaseWindowIdentity.require_value(),
            hide_if_startup=False,
        )

    def show_about(self) -> None:
        """Open the package-owned application identity and version window."""
        self.show_window(
            self.about_window_identity.require_value(),
            hide_if_startup=False,
        )

    def _on_create_custom_function(self) -> None:
        CustomFunctionManagerDialog.prompt_create_custom_function(self)

    def _on_manage_custom_functions(self) -> None:
        dialog = CustomFunctionManagerDialog(parent=self)
        dialog.exec()
