"""Domainless PySide6 main window base for ArrayPipe desktop applications."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arraypipe.qt.services.ui_agent_bridge import ArrayPipeUiAgentBridgeService
from formbridge.bridge.in_process import (
    UiBridgeOperationTracker,
    UiObjectStateSnapshotProvider,
)
from formbridge.bridge.registry import (
    CompositeUiBridgeProviderSet,
    UiBridgeProviderSetABC,
    UiBridgeRegistrationContext,
    UiBridgeSurfaceRegistry,
)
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
    QFileDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arraypipe.agent.dto.session import PipelineFileRequest
from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.authoring.session.operations.pipelines import LoadPipelineFile
from arraypipe.io.pipeline_import import PipelineImporter
from arraypipe.authoring.ui_identities import (
    DatasetListWidgetIdentity,
    KnowledgeBaseWindowIdentity,
    MainWindowWidgetIdentity,
    PipelineEditorWidgetIdentity,
    SystemMonitorWindowIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.desktop.update import (
    DesktopUpdateService,
)
from arraypipe.desktop.zmq_version_restart import (
    ZMQVersionRestartWorkflow,
)
from arraypipe.qt.config import QtGuiRuntimeContext
from arraypipe.qt.dialogs.custom_function_manager_dialog import (
    CustomFunctionManagerDialog,
)
from arraypipe.qt.services.main_window_workflows import (
    MainWindowEmbeddedWidgets,
)
from arraypipe.qt.session_rendering import GuiRenderer, QtSessionEventRelay
from arraypipe.session.datasets import DATASET_LIST_SCOPE_ID
from arraypipe.qt.windows.about_window import AboutApplicationWindow
from arraypipe.authoring.ui_identities import AboutApplicationWindowIdentity
from formbridge.selection import AllItems
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.qt.services.window_handlers import ArrayPipeWindowCreationAuthority
from arraypipe.qt.config import BaseShortcutConfig
from arraypipe.qt.config import BaseUIConfig
from typing import ClassVar
from arraypipe.qt.windows.managed_windows import DatasetManagerWindow
from arraypipe.desktop.update import DesktopUpdate
from arraypipe.desktop.update import DesktopUpdateCheckFailure
from arraypipe.desktop.update import DesktopUpdateCheckResult
from arraypipe.desktop.restart import DesktopWindowRestart
from arraypipe.session.session_policies import DispatcherThread
from zmqruntime import EndpointConnectionCancelledError
from formbridge.services.zmq_server_scan_service import EndpointObservationSnapshot
from zmqruntime.startup import EndpointStartupStatus
from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection
from arraypipe.execution.session_events import ExecutionStateChanged
from arraypipe.desktop.update import ExplicitUpdateCheck
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.qt.windows.help_window import HelpWindow
from arraypipe.authoring.ui_identities import LogViewerWindowIdentity
from arraypipe.qt.windows.managed_windows import LogViewerWindowWrapper
from arraypipe.qt.services.main_window_workflows import MainWindowSpecDefinition
from arraypipe.qt.main_window_presenters import MainWindowUiServices
from objectstate.object_state import ObjectState
from objectstate.object_state import ObjectStateRegistry
from arraypipe.qt.windows.managed_windows import PipelineEditorWindow
from arraypipe.execution.session_events import ProgressEvent
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QMainWindow
from PySide6.QtCore import QTimer
from arraypipe.execution.session_events import RuntimeProjectionChanged
from formbridge.selection import SelectedItems
from arraypipe.execution.session_events import ServerCompatibilityObserved
from arraypipe.execution.session_events import ServerConnectionChanged
from arraypipe.session.session import Session
from arraypipe.execution.session_events import SessionEventObserver
from PySide6.QtCore import Signal
from arraypipe.desktop.update import StartupUpdateCheck
from arraypipe.qt.services.window_config import StartupWindowPresentation
from pyqt_reactive.services.time_travel_navigation import TimeTravelNavigator
from formbridge.bridge.server import UiBridgeControlServer
from pyqt_reactive.bridge.host import UiBridgeHostWindow
from formbridge.bridge.identities import UiLiveOverviewStateSurfaceIdentity
from formbridge.bridge.contracts import UiOwnedStateSurface
from formbridge.bridge.identities import UiStableWindowIdentity
from pyqt_reactive.services.scope_window_factory import WindowFactory
from arraypipe.qt.services.window_config import WindowSpec
from arraypipe.qt.windows.managed_windows import ZMQServerManagerWindow
import asyncio
from typing import cast
from arraypipe.qt.services.logging_config import configure_gui_logging
from arraypipe.config.pipeline_config import get_all_streaming_ports
from arraypipe.qt.services.window_handlers import register_arraypipe_window_handlers
from arraypipe.qt.config import save_ui_config_sync_for
from arraypipe.qt.windows.dual_editor_window import select_step_editor_tab_after_time_travel
from arraypipe.qt.windows.dual_editor_window import step_function_scope
from arraypipe.qt.services.embedded_code_documents import EmbeddedCodeDocumentRegistrationABC

import arraypipe.qt.services.ui_bridge_dataset_manager  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_live_overview  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_pipeline_editor  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_windows  # noqa: F401  (provider set)


@dataclass(frozen=True, slots=True)
class ArrayPipeUiBridgeCompositionRoot:
    """Build an in-process UI bridge service from registered provider sets."""

    bridge_service_class: ClassVar[type[ArrayPipeUiAgentBridgeService]] = (
        ArrayPipeUiAgentBridgeService
    )

    provider_set: UiBridgeProviderSetABC
    session: Session

    @classmethod
    def for_main_window(cls, main_window) -> ArrayPipeUiBridgeCompositionRoot:
        return cls(
            CompositeUiBridgeProviderSet(
                tuple(
                    provider_set_type.for_main_window(main_window)
                    for provider_set_type in UiBridgeProviderSetABC.__registry__.values()
                    if provider_set_type.compose_for_main_window
                )
            ),
            main_window.session,
        )

    def build_service(self) -> ArrayPipeUiAgentBridgeService:
        snapshot_provider = UiObjectStateSnapshotProvider(
            before_restore=self.session.require_definition_mutation_allowed,
        )
        operation_tracker = UiBridgeOperationTracker()
        registry = UiBridgeSurfaceRegistry()
        registry.register_live_overview_contributor(operation_tracker)
        self.provider_set.register(
            UiBridgeRegistrationContext(
                registry=registry,
                snapshot_provider=snapshot_provider,
            )
        )
        return self.bridge_service_class(
            registry=registry,
            snapshot_provider=snapshot_provider,
            operation_tracker=operation_tracker,
            object_state_mutation_authorizer=(
                self.session.require_definition_mutation_allowed_for_object_scope
            ),
            session=self.session,
        )


logger = logging.getLogger(__name__)


class ArrayPipeMainWindow(QMainWindow, UiBridgeHostWindow, SessionEventObserver):
    """Generic PySide6 main window hosting ArrayPipe docking workspaces.

    Applications subclass this window to declare their dataset-manager widget,
    ``BaseUIConfig`` subclass, ``Session`` subclass, UI bridge composition root,
    window specs/handlers, and domain-specific menu actions.
    """

    dataset_manager_class: ClassVar[type[QWidget]] = ArrayPipeDatasetManagerWidget
    dataset_manager_window_class: ClassVar[type[QDialog]] = DatasetManagerWindow
    zmq_server_manager_window_class: ClassVar[type[QDialog]] = ZMQServerManagerWindow
    about_window_identity: ClassVar[type[UiStableWindowIdentity]] = (
        AboutApplicationWindowIdentity
    )
    about_window_class: ClassVar[type[QDialog]] = AboutApplicationWindow
    ui_config_type: ClassVar[type[BaseUIConfig]] = BaseUIConfig
    shortcut_config_type: ClassVar[type[BaseShortcutConfig]] = BaseShortcutConfig
    session_class: ClassVar[type[Session]] = Session
    ui_services_class: ClassVar[type[MainWindowUiServices]] = MainWindowUiServices
    ui_bridge_composition_root_class: ClassVar[
        type[ArrayPipeUiBridgeCompositionRoot]
    ] = ArrayPipeUiBridgeCompositionRoot
    UI_STATE_SURFACE_DECLARATIONS = (
        UiOwnedStateSurface(
            identity=UiLiveOverviewStateSurfaceIdentity,
            title="UI live overview",
            payload_schema="arraypipe.ui.live_overview_state.v1",
        ),
    )
    UI_BRIDGE_WIDGET_IDENTITY = MainWindowWidgetIdentity
    config_changed = Signal(object)  # GlobalPipelineConfig
    ui_config_changed = Signal(object)  # BaseUIConfig
    status_message = Signal(str)
    runtime_context: QtGuiRuntimeContext
    function_catalog_service: ZMQFunctionCatalogService
    service_adapter: MainWindowUiServices
    zmq_version_restart_workflow: ZMQVersionRestartWorkflow
    desktop_update_service: DesktopUpdateService
    session: Session
    dock_layout_store: DockLayoutStore
    _ui_bridge_server: UiBridgeControlServer | None
    shortcut_lifecycle: ShortcutLifecycle
    window_specs: dict[str, WindowSpec]
    time_travel_widget: TimeTravelWidget
    time_travel_navigator: TimeTravelNavigator
    check_for_updates_action: QAction
    _zmq_status_indicator: StatusIndicator
    _status_progress_bar: QProgressBar
    def __init__(
        self,
        *,
        runtime_context: QtGuiRuntimeContext,
        function_catalog_service: ZMQFunctionCatalogService,
    ) -> None:
        super().__init__()

        self.runtime_context = runtime_context
        self.function_catalog_service = function_catalog_service

        self.storage_registry = storage_registry
        self.file_manager = FileManager(self.storage_registry)

        main_window_services = self.ui_services_class(
            self,
            widget_gui_config=runtime_context.ui_config,
            function_catalog_service=function_catalog_service,
            dataset_manager_class=self.dataset_manager_class,
        )
        self.service_adapter = main_window_services
        self.desktop_update_service = DesktopUpdateService(self)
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
        self._ui_bridge_server = None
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
            dialog_service=self.service_adapter,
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
        EmbeddedCodeDocumentRegistrationABC.populate_tools_menu_for_all(self, tools_menu)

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
        main_window_embedded_code_documents_register_all(self)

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

    def _init_domain_services(
        self,
        main_window_services: MainWindowUiServices,
    ) -> None:
        """Optional hook for subclass desktop/update/restart service setup."""
        del main_window_services

    def _create_session(
        self,
        main_window_services: MainWindowUiServices,
    ) -> Session:
        return self.session_class(
            transport_config=self.runtime_context.ui_config.zmq,
            global_config=self.pipeline_runtime_config,
            main_thread=DispatcherThread(main_window_services.ui_dispatcher),
            progress_interval_seconds=(
                self.runtime_context.ui_config.progress.update_interval_ms / 1000
            ),
        )

    def _init_post_status_bar_workflows(self) -> None:
        """Optional hook for workflows initialized after status bar creation."""

    def _default_window_spec_definitions(self) -> tuple[MainWindowSpecDefinition, ...]:
        """Standard ArrayPipe WindowManager-managed window definitions."""
        plain_windows = (
            (PipelineEditorWidgetIdentity, PipelineEditorWindow),
            (ZmqServerManagerWindowIdentity, self.zmq_server_manager_window_class),
            (KnowledgeBaseWindowIdentity, HelpWindow),
            (self.about_window_identity, self.about_window_class),
        )
        return (
            MainWindowSpecDefinition(
                identity=DatasetListWidgetIdentity,
                window_class=self.dataset_manager_window_class,
                initialize_on_startup=True,
            ),
            MainWindowSpecDefinition(
                identity=LogViewerWindowIdentity,
                window_class=LogViewerWindowWrapper,
                initialize_on_startup=True,
                startup_presentation=StartupWindowPresentation.HIDE,
            ),
            *(
                MainWindowSpecDefinition(identity=identity, window_class=window_class)
                for identity, window_class in plain_windows
            ),
        )

    def _extra_window_spec_definitions(self) -> tuple[MainWindowSpecDefinition, ...]:
        """Optional hook for domain-specific floating child window definitions."""
        return ()

    def _get_window_specs(self) -> dict[str, WindowSpec]:
        """Return declarative WindowManager specs for floating child windows."""
        definitions = (
            *self._default_window_spec_definitions(),
            *self._extra_window_spec_definitions(),
        )
        specs = tuple(definition.build() for definition in definitions)
        return {spec.window_id: spec for spec in specs}

    def _register_window_handlers(self) -> None:
        """Register application ScopeWindowRegistry handlers for this main window."""
        register_arraypipe_window_handlers(
            ArrayPipeWindowCreationAuthority(
                dataset_manager_type=self.dataset_manager_class,
                ui_config_type=self.ui_config_type,
            )
        )

    def _start_domain_background_services(self) -> None:
        """Optional hook started after visual readiness (e.g. update checks)."""

    @property
    def pipeline_runtime_config(self) -> GlobalPipelineConfig:
        return self.runtime_context.pipeline_runtime

    def set_pipeline_runtime_config(self, new_config: GlobalPipelineConfig) -> None:
        self.runtime_context = self.runtime_context.with_pipeline_runtime(new_config)

    def set_ui_config(self, new_config: BaseUIConfig) -> None:
        """Apply and publish one UI configuration without partial live state."""
        if type(new_config) is not self.ui_config_type:
            raise TypeError(
                f"{type(self).__name__}.set_ui_config requires "
                f"{self.ui_config_type.__name__}; got {type(new_config).__name__}."
            )
        previous_config = self.runtime_context.ui_config
        try:
            if new_config.logging != previous_config.logging:
                configure_gui_logging(new_config.logging)
            self._apply_ui_config_consumers(new_config)
        except Exception:
            try:
                if new_config.logging != previous_config.logging:
                    configure_gui_logging(previous_config.logging)
                self._apply_ui_config_consumers(previous_config)
            except Exception:
                logger.exception(
                    "Failed to restore live UI consumers after configuration "
                    "application failed"
                )
            raise
        self.runtime_context = self.runtime_context.with_ui_config(new_config)
        self.service_adapter.widget_gui_config = new_config
        self.ui_config_changed.emit(new_config)
        if new_config.zmq != previous_config.zmq:
            self.service_adapter.execute_async_operation(
                self._prepare_execution_services
            )

    def _apply_ui_config_consumers(self, config: BaseUIConfig) -> None:
        self._apply_list_preview_config(config)
        self._reconcile_ui_bridge(config)
        self.system_monitor.update_config(config.performance_monitor)
        self.dataset_manager_widget.set_ui_config(config)
        self.shortcut_lifecycle.apply(config.shortcuts)
        self.zmq_manager_widget.set_zmq_config(
            config.zmq,
            self.zmq_server_manager_ports_to_scan(config),
        )
        self.zmq_manager_widget.set_progress_config(config.progress)

    def _apply_list_preview_config(self, config: BaseUIConfig) -> None:
        for manager in (self.dataset_manager_widget, self.pipeline_editor_widget):
            manager.set_preview_config(config.list_previews)

    def start_background_services(self) -> None:
        """Start non-visual services after the initialized window has painted."""
        self.service_adapter.execute_async_operation(self._prepare_execution_services)
        self._start_ui_bridge_if_enabled()
        self._check_for_updates_on_startup()
        self._start_domain_background_services()
        logger.info("Background service initialization started")

    async def _prepare_execution_services(self) -> None:
        """Start the shared endpoint, then prewarm its callable catalog."""
        try:
            await self.session.ensure_server()
        except EndpointConnectionCancelledError:
            logger.debug("Execution-service preparation cancelled during teardown")
            return
        await asyncio.wrap_future(self.function_catalog_service.prepare())

    def _start_ui_bridge_if_enabled(self) -> None:
        app_name = Application.active().display_name
        try:
            binding = self._reconcile_ui_bridge(self.runtime_context.ui_config)
            if binding is None:
                logger.debug("%s UI bridge is disabled", app_name)
                return
            logger.info(
                "%s UI bridge started on %s:%s; descriptor=%s",
                app_name,
                binding.connection.host,
                binding.connection.port,
                binding.descriptor_file_path,
            )
            self.zmq_manager_widget.set_zmq_config(
                self.runtime_context.ui_config.zmq,
                self.zmq_server_manager_ports_to_scan(),
            )
            self.zmq_manager_widget.set_progress_config(
                self.runtime_context.ui_config.progress
            )
        except Exception as exc:
            logger.error(
                "Failed to start %s UI bridge: %s", app_name, exc, exc_info=True
            )

    def _close_ui_bridge_server(self) -> None:
        if self._ui_bridge_server is not None:
            self._ui_bridge_server.stop()
            self._ui_bridge_server = None

    def _reconcile_ui_bridge(self, config: BaseUIConfig):
        bridge_config, transport_config = config.agent_bridge, config.zmq
        current = self._ui_bridge_server
        if not bridge_config.enabled:
            self._close_ui_bridge_server()
            return None
        if current is not None and current.matches_configuration(
            bridge_config, transport_config
        ):
            return current.binding
        if current is not None:
            current.stop()
            self._ui_bridge_server = None
        candidate = None
        try:
            candidate = self._create_ui_bridge_server(bridge_config, transport_config)
            binding = candidate.start()
        except Exception as replacement_error:
            if candidate is not None:
                try:
                    candidate.stop()
                except Exception as cleanup_error:
                    self._ui_bridge_server = candidate
                    raise RuntimeError(
                        "UI bridge replacement failed and the candidate bridge could not be stopped."
                    ) from ExceptionGroup(
                        "UI bridge replacement and candidate cleanup errors",
                        (replacement_error, cleanup_error),
                    )
            if current is not None:
                try:
                    rollback = self._create_ui_bridge_server(
                        current.config, current.transport_config
                    )
                    rollback.start()
                except Exception as rollback_error:
                    raise RuntimeError(
                        "UI bridge replacement failed and the previous bridge could not be restored."
                    ) from ExceptionGroup(
                        "UI bridge replacement and rollback errors",
                        (replacement_error, rollback_error),
                    )
                self._ui_bridge_server = rollback
            raise
        self._ui_bridge_server = candidate
        return binding

    def _create_ui_bridge_server(self, bridge_config, transport_config):
        return UiBridgeControlServer(
            self.ui_bridge_composition_root_class.for_main_window(self).build_service(),
            bridge_config,
            transport_config,
        )

    def zmq_server_manager_ports_to_scan(
        self,
        ui_config: BaseUIConfig | None = None,
    ) -> list[int]:
        config = self.runtime_context.ui_config if ui_config is None else ui_config
        zmq_config = config.zmq
        ports_to_scan = [
            zmq_config.default_port,
            *get_all_streaming_ports(
                num_ports_per_type=zmq_config.ports_per_server_type
            ),
        ]
        server = self._ui_bridge_server
        bridge_port = (
            server.binding.connection.port
            if server is not None and server.is_running
            else None
        )
        if bridge_port is not None and bridge_port not in ports_to_scan:
            ports_to_scan.append(bridge_port)
        return ports_to_scan

    def _connect_object_state_lifecycle(self) -> None:
        """Own the ObjectStateRegistry subscriptions rendered by this main window."""
        self.time_travel_navigator = TimeTravelNavigator(
            function_scope=step_function_scope,
            target_shown=select_step_editor_tab_after_time_travel,
        )
        self._time_travel_complete_subscription = (
            ObjectStateRegistry.add_time_travel_complete_callback(
                self.time_travel_navigator.on_time_travel_complete
            )
        )
        self.destroyed.connect(self._time_travel_complete_subscription.release)

        self._object_state_unregister_subscription = (
            ObjectStateRegistry.add_unregister_callback(
                self._on_object_state_unregistered
            )
        )
        self.destroyed.connect(self._object_state_unregister_subscription.release)

    def _connect_zmq_lifecycle(self) -> None:
        """Project endpoint authority and use lifecycle events as invalidations."""
        self.zmq_manager_widget.endpoint_snapshot_changed.connect(
            self._apply_zmq_endpoint_snapshot
        )
        self.zmq_manager_widget.endpoint_terminated.connect(
            self.session.client.endpoint_terminated
        )

    def _observe_zmq_startup_status(self, status: EndpointStartupStatus) -> None:
        self.zmq_manager_widget.observe_endpoint_startup(
            self.runtime_context.ui_config.zmq.default_port,
            status,
        )
        self.zmq_manager_widget.refresh_servers()

    def _apply_zmq_endpoint_snapshot(
        self,
        snapshot: EndpointObservationSnapshot,
    ) -> None:
        port = self.runtime_context.ui_config.zmq.default_port
        status = snapshot.status_for_port(port)
        status.present(self._zmq_status_indicator, "ZMQ")
        self.dataset_manager_widget.update_button_states()
        self.pipeline_editor_widget.update_button_states()
        self._zmq_status_indicator.setToolTip(
            f"Execution endpoint {port}: {status.message}"
        )

    def _setup_global_shortcuts(self) -> None:
        """Setup global keyboard shortcuts from declarative ShortcutConfig."""
        time_travel_commands = self.time_travel_widget.commands

        def time_travel_back() -> None:
            time_travel_commands.back()

        def time_travel_forward() -> None:
            time_travel_commands.forward()

        def time_travel_to_head() -> None:
            time_travel_commands.to_head()

        self.shortcut_lifecycle.bind_command(
            lambda config: config.time_travel_back,
            "Step back in history",
            time_travel_back,
        )
        self.shortcut_lifecycle.bind_command(
            lambda config: config.time_travel_forward,
            "Step forward in history",
            time_travel_forward,
        )
        self.shortcut_lifecycle.bind_command(
            lambda config: config.time_travel_to_head,
            "Return to history head",
            time_travel_to_head,
        )
        shortcuts = self.runtime_context.ui_config.shortcuts
        self.shortcut_lifecycle.apply(shortcuts)
        logger.info(
            "Global shortcuts (event filter): %s=back, %s=forward, %s=head",
            shortcuts.time_travel_back,
            shortcuts.time_travel_forward,
            shortcuts.time_travel_to_head,
        )

    def new_pipeline(self) -> None:
        session = self.pipeline_editor_widget.session
        if session.current_scope_id:
            session.set_pipeline(session.current_scope_id, [])

    def open_pipeline(self, selected_path: Path | None = None) -> None:
        session = self.pipeline_editor_widget.session
        file_path = selected_path
        if file_path is None:
            selected, _ = QFileDialog.getOpenFileName(
                self, "Open Pipeline", "", PipelineImporter.file_filter(),
            )
            if not selected:
                return
            file_path = Path(selected)
        result = LoadPipelineFile(session).invoke(
            PipelineFileRequest(scope_id=session.current_scope_id, path=str(file_path)),
        )
        if result.errors:
            QMessageBox.critical(self, "Open Pipeline", result.errors[0].message)

    def save_pipeline(self, selected_path: Path | None = None) -> None:
        file_path = selected_path
        if file_path is None:
            app_name = Application.active().display_name
            selected, _ = QFileDialog.getSaveFileName(
                self, "Save Pipeline", "pipeline.py", f"{app_name} Pipelines (*.py)",
            )
            if not selected:
                return
            file_path = Path(selected).with_suffix(".py")
        try:
            file_path.write_text(
                self.pipeline_editor_widget.code_document_source(clean=True),
                encoding="utf-8",
            )
        except Exception as error:
            logger.exception("Failed to save pipeline %s", file_path)
            QMessageBox.critical(self, "Save Pipeline", str(error))

    def load_orchestrator_configuration(self) -> None:
        """Open the dataset code document for the selected datasets."""
        self.dataset_manager_widget.show_dataset_code(SelectedItems)

    def save_orchestrator_configuration(self) -> None:
        """Open the dataset code document with every dataset, for export."""
        self.dataset_manager_widget.show_dataset_code(AllItems)

    def show_configuration(self) -> None:
        """Open the registered application configuration window."""
        WindowFactory.create_window_for_scope("")

    def _on_object_state_unregistered(self, scope_id: str, state: ObjectState) -> None:
        """Auto-close editor windows when time-travel unregisters their ObjectState."""
        del state
        if WindowManager.is_open(scope_id):
            WindowManager.close_window(scope_id)
            logger.info(
                "TIME_TRAVEL: Auto-closed window for unregistered state: %s",
                scope_id,
            )

    def on_config_changed(self, new_config: GlobalPipelineConfig) -> None:
        """Handle global configuration changes."""
        self.set_pipeline_runtime_config(new_config)
        self.service_adapter.set_global_config(new_config)
        self.session.adopt_global_config(new_config)

    def _close_window_resources(self) -> None:
        failures: list[Exception] = []

        def attempt(description: str, operation: Callable[[], object]) -> None:
            try:
                operation()
            except Exception as exc:
                logger.warning("Error %s: %s", description, exc)
                failures.append(exc)

        attempt("stopping UI bridge server", self._close_ui_bridge_server)
        attempt(
            "stopping system monitor",
            lambda: self.embedded_widgets.require_system_monitor().stop_monitoring(),
        )
        attempt(
            "cleaning up dataset manager",
            lambda: self.embedded_widgets.require_dataset_manager().cleanup(),
        )
        attempt("closing the session", self.session.close)
        attempt(
            "cleaning up ZMQ server manager",
            lambda: self.embedded_widgets.require_zmq_manager().cleanup(),
        )
        try:
            open_scopes = WindowManager.get_open_scopes()
        except Exception as exc:
            logger.warning("Error enumerating managed windows: %s", exc)
            failures.append(exc)
            open_scopes = ()
        for scope_id in open_scopes:
            attempt(
                f"closing managed window {scope_id}",
                lambda scope_id=scope_id: WindowManager.close_window(scope_id),
            )
        for window_name, window in list(self.floating_windows.items()):
            def close_floating_window(window=window) -> None:
                try:
                    window.close()
                finally:
                    window.deleteLater()
            attempt(f"cleaning up window {window_name}", close_floating_window)
        self.floating_windows.clear()
        try:
            top_level_widgets = QApplication.topLevelWidgets()
        except Exception as exc:
            logger.warning("Error enumerating top-level widgets: %s", exc)
            failures.append(exc)
            top_level_widgets = ()
        for widget in top_level_widgets:
            if widget is not self:
                attempt("closing top-level widget", widget.close)
        attempt("closing asynchronous UI services", self.service_adapter.close)
        if failures:
            raise ExceptionGroup("Main-window cleanup failed", failures)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Handle application close event cleanly."""
        logger.info("Starting application shutdown...")

        failures: list[Exception] = []
        shutdown_operations = (
            ("saving dock layout", lambda: self.dock_layout_store.save(self)),
            (
                "closing ObjectState subscriptions",
                self._close_object_state_subscriptions,
            ),
            ("closing shortcut routing", self.shortcut_lifecycle.close),
            ("closing window resources", self._close_window_resources),
        )
        for description, operation in shutdown_operations:
            try:
                operation()
            except Exception as error:
                logger.warning("Error %s: %s", description, error)
                failures.append(error)
        if failures:
            try:
                raise ExceptionGroup("Application shutdown was incomplete", failures)
            except ExceptionGroup:
                logger.exception("One or more application shutdown operations failed")

        event.accept()
        logger.info(
            "%s PySide6 application closed",
            Application.active().display_name,
        )

        application = QApplication.instance()
        if application is not None:
            QTimer.singleShot(100, application.quit)

    def _close_object_state_subscriptions(self) -> None:
        """Release main-window and time-travel registry ownership."""
        self._time_travel_complete_subscription.release()
        self._object_state_unregister_subscription.release()
        self.time_travel_widget.close()

    def _render_runtime_progress(self, projection: ExecutionRuntimeProjection) -> None:
        initializing = bool(self.session.init_pending)
        self._status_progress_bar.setRange(
            0, 100 if projection.has_active_work or not initializing else 0
        )
        self._status_progress_bar.setValue(round(projection.overall_percent))
        self._status_progress_bar.setVisible(projection.has_active_work or initializing)

    def on_progress_changed(self, event: ProgressEvent) -> None:
        del event
        self._render_runtime_progress(self.session.runtime_projection)

    def on_runtime_projection_changed(self, event: RuntimeProjectionChanged) -> None:
        self._render_runtime_progress(cast(ExecutionRuntimeProjection, event.projection))

    def on_server_connection_changed(self, event: ServerConnectionChanged) -> None:
        self._observe_zmq_startup_status(event.status)

    def on_server_compatibility_observed(
        self,
        event: ServerCompatibilityObserved,
    ) -> None:
        self.zmq_version_restart_workflow.observe_compatibility(event.compatibility)

    def on_execution_state_changed(self, event: ExecutionStateChanged) -> None:
        self.zmq_version_restart_workflow.observe_execution_state(event.state)

    def save_ui_config(self) -> bool:
        """Persist UI configuration before a desktop session restart."""
        return save_ui_config_sync_for(
            self.runtime_context.ui_config,
            self.ui_config_type,
        )

    def session_restart_available(self) -> bool:
        return DesktopWindowRestart(self).available()

    def restart_session(self) -> None:
        """Restart through the session/history-preserving desktop lifecycle."""
        DesktopWindowRestart(self).request()

    def check_for_updates(self) -> None:
        """Start an explicit, asynchronous stable-release check."""
        if not self.desktop_update_service.check_for_updates(ExplicitUpdateCheck):
            return
        self.check_for_updates_action.setEnabled(False)
        self.status_message.emit(
            f"Checking for {Application.active().display_name} updates…"
        )

    def _check_for_updates_on_startup(self) -> None:
        """Start one quiet update check after the desktop UI is ready."""
        if not self.runtime_context.ui_config.check_for_updates_on_startup:
            return
        if self.desktop_update_service.check_for_updates(StartupUpdateCheck):
            self.check_for_updates_action.setEnabled(False)

    def _apply_available_update(self, update: DesktopUpdate) -> None:
        """Handle a confirmed available update; subclasses may plug in an auto-updater."""
        self.desktop_update_service.open_update(update)

    def _on_update_check_completed(
        self,
        result: DesktopUpdateCheckResult,
    ) -> None:
        self.check_for_updates_action.setEnabled(
            self.desktop_update_service.is_configured
        )
        update = result.update
        if not update.update_available:
            result.origin.handle_on_update_check_completed(self, update)
            return

        app_name = Application.active().display_name
        self.status_message.emit(f"{app_name} {update.latest_version} is available")
        if not self.service_adapter.confirm_yes_cancel(
            icon=QMessageBox.Icon.Question,
            title=f"{app_name} Update Available",
            text=(
                f"{app_name} {update.latest_version} is available "
                f"(installed: {update.installed_version}).\n\n"
                f"Install the update now? {app_name} will save the complete working "
                "session and edit history, close, verify a replacement "
                "environment, then switch over and restore the session."
            ),
        ):
            return
        self._apply_available_update(update)

    def _on_update_check_failed(self, failure: DesktopUpdateCheckFailure) -> None:
        self.check_for_updates_action.setEnabled(
            self.desktop_update_service.is_configured
        )
        failure.origin.answer_quiet(failure, self, logger)


def main_window_embedded_code_documents_register_all(main_window: object) -> None:
    for declaration_type in EmbeddedCodeDocumentRegistrationABC.__registry__.values():
        declaration_type.register_for_main_window(main_window)
