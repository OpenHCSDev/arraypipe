"""Lifecycle, config, ZMQ/bridge, shortcut, and update base for ArrayPipeMainWindow."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Future
from typing import ClassVar, cast

from formbridge.bridge.contracts import UiOwnedStateSurfaceDeclaration
from formbridge.bridge.identities import (
    UiLiveOverviewStateSurfaceIdentityDeclaration,
    UiStableWindowIdentityDeclaration,
)
from formbridge.bridge.server import UiBridgeControlServer
from formbridge.selection import AllItems, SelectedItems
from formbridge.services.zmq_server_scan_service import EndpointObservationSnapshot
from objectstate.object_state import ObjectState, ObjectStateRegistry
from pyqt_reactive.bridge.host import UiBridgeHostWindow
from pyqt_reactive.services.application_shortcuts import ShortcutLifecycle
from pyqt_reactive.services.scope_window_factory import WindowFactory
from pyqt_reactive.services.time_travel_navigation import TimeTravelNavigator
from pyqt_reactive.services.window_manager import WindowManager
from pyqt_reactive.widgets.shared.dock_layout import DockLayoutStore
from pyqt_reactive.widgets.status_indicator import StatusIndicator
from pyqt_reactive.widgets.time_travel import TimeTravelWidget
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QProgressBar, QWidget
from zmqruntime import EndpointConnectionCancelledError
from zmqruntime.startup import EndpointStartupStatus

from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.authoring.ui_identities import (
    AboutApplicationWindowIdentity,
    DatasetListWidgetIdentity,
    KnowledgeBaseWindowIdentity,
    LogViewerWindowIdentity,
    MainWindowWidgetIdentity,
    PipelineEditorWidgetIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.config.pipeline_config import (
    GlobalPipelineConfig,
    get_all_streaming_ports,
)
from arraypipe.desktop.restart import DesktopWindowRestart
from arraypipe.desktop.update import (
    DesktopUpdate,
    DesktopUpdateCheckFailure,
    DesktopUpdateCheckResult,
    DesktopUpdateDialogPresenter,
    DesktopUpdateService,
    ExplicitUpdateCheck,
    StartupUpdateCheck,
)
from arraypipe.desktop.zmq_version_restart import (
    ZMQVersionRestartDialogPresenter,
    ZMQVersionRestartWorkflow,
)
from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection
from arraypipe.execution.session_events import (
    ExecutionStateChanged,
    ProgressEvent,
    RuntimeProjectionChanged,
    ServerCompatibilityObserved,
    ServerConnectionChanged,
    SessionEventObserver,
)
from arraypipe.qt.config import (
    BaseShortcutConfig,
    BaseUIConfig,
    QtGuiRuntimeContext,
    save_ui_config_sync_for,
)
from arraypipe.qt.main_window_presenters import MainWindowUiServices
from arraypipe.qt.services.logging_config import configure_gui_logging
from arraypipe.qt.services.main_window_workflows import (
    MainWindowLifecycleWorkflow,
    MainWindowPipelineActions,
    MainWindowSpecDefinition,
    MainWindowUiBridgeLifecycle,
)
from arraypipe.qt.services.ui_bridge_composition_root import (
    ArrayPipeUiBridgeCompositionRoot,
)
from arraypipe.qt.services.window_config import StartupWindowPresentation, WindowSpec
from arraypipe.qt.services.window_handlers import (
    ArrayPipeWindowCreationAuthority,
    register_arraypipe_window_handlers,
)
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.qt.windows.about_window import AboutApplicationWindow
from arraypipe.qt.windows.dual_editor_window import (
    select_step_editor_tab_after_time_travel,
    step_function_scope,
)
from arraypipe.qt.windows.help_window import HelpWindow
from arraypipe.qt.windows.managed_windows import (
    DatasetManagerWindow,
    LogViewerWindowWrapper,
    PipelineEditorWindow,
    ZMQServerManagerWindow,
)
from arraypipe.session.session import Session
from arraypipe.session.session_policies import DispatcherThread

logger = logging.getLogger(__name__)


class ArrayPipeMainWindowLifecycle(QMainWindow, UiBridgeHostWindow, SessionEventObserver):
    """Runtime lifecycle, configuration, bridge, shortcut, and update owner."""

    dataset_manager_class: ClassVar[type[QWidget]] = ArrayPipeDatasetManagerWidget
    dataset_manager_window_class: ClassVar[type[QDialog]] = DatasetManagerWindow
    zmq_server_manager_window_class: ClassVar[type[QDialog]] = ZMQServerManagerWindow
    about_window_identity: ClassVar[type[UiStableWindowIdentityDeclaration]] = (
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
        UiOwnedStateSurfaceDeclaration(
            identity=UiLiveOverviewStateSurfaceIdentityDeclaration,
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
    execution_services_prepared: Future[None] | None
    service_adapter: MainWindowUiServices
    zmq_version_restart_presenter: ZMQVersionRestartDialogPresenter
    zmq_version_restart_workflow: ZMQVersionRestartWorkflow
    desktop_update_service: DesktopUpdateService
    desktop_update_presenter: DesktopUpdateDialogPresenter
    session: Session
    dock_layout_store: DockLayoutStore
    ui_bridge_lifecycle: MainWindowUiBridgeLifecycle
    shortcut_lifecycle: ShortcutLifecycle
    window_specs: dict[str, WindowSpec]
    lifecycle_workflow: MainWindowLifecycleWorkflow
    time_travel_widget: TimeTravelWidget
    time_travel_navigator: TimeTravelNavigator
    check_for_updates_action: QAction
    _zmq_status_indicator: StatusIndicator
    _status_progress_bar: QProgressBar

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
        self.execution_services_prepared = self.service_adapter.execute_async_operation(
            self._prepare_execution_services
        )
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

    def _reconcile_ui_bridge(self, config: BaseUIConfig):
        return self.ui_bridge_lifecycle.reconcile(
            config=config.agent_bridge,
            transport_config=config.zmq,
            create_server=self._create_ui_bridge_server,
        )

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
        bridge_port = self.ui_bridge_lifecycle.bound_port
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
        MainWindowPipelineActions(self, self.pipeline_editor_widget).new_pipeline()

    def open_pipeline(self) -> None:
        MainWindowPipelineActions(self, self.pipeline_editor_widget).open_pipeline()

    def save_pipeline(self) -> None:
        MainWindowPipelineActions(self, self.pipeline_editor_widget).save_pipeline()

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
        self.lifecycle_workflow.propagate_config(new_config)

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
            ("closing window resources", self.lifecycle_workflow.close),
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

    def on_progress_changed(self, event: ProgressEvent) -> None:
        del event
        self.lifecycle_workflow.refresh_progress()

    def on_runtime_projection_changed(self, event: RuntimeProjectionChanged) -> None:
        self.lifecycle_workflow.runtime_progress_changed(
            cast(ExecutionRuntimeProjection, event.projection)
        )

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
        if not self.desktop_update_presenter.confirm_update(update):
            return
        self._apply_available_update(update)

    def _on_update_check_failed(self, failure: DesktopUpdateCheckFailure) -> None:
        self.check_for_updates_action.setEnabled(
            self.desktop_update_service.is_configured
        )
        failure.origin.answer_quiet(failure, self, logger)
