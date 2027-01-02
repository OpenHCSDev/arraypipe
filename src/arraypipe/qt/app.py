"""Domainless PySide6 QApplication base for ArrayPipe desktop applications."""

from __future__ import annotations

import gc
import logging
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import ClassVar

from objectstate import set_global_config, spawn_thread_with_context
from objectstate.object_state import ObjectState, ObjectStateRegistry
from polystore.base import ensure_storage_registry, storage_registry
from polystore.filemanager import FileManager
from pyqt_reactive.utils.scroll_filter import install_shift_wheel_scrolling
from PySide6 import QtCore
from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.qt.config import BaseUIConfig, QtGuiRuntimeContext
from arraypipe.qt.main_window import ArrayPipeMainWindow
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from abc import abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Generic, TypeVar
from arraypipe.axes.axis_declarations import Axis, Grouping
from formbridge.core.log_utils import LogFileInfo
from formbridge.protocols.codegen_provider import (
    CodegenProviderABC,
    register_codegen_provider,
)
from formbridge.protocols.component_selection import (
    ComponentSelectionProviderABC,
    FunctionSelectionProviderABC,
    register_component_selection_provider,
    register_function_selection_provider,
)
from formbridge.protocols.form_config import FormGenConfig, set_form_config
from formbridge.protocols.log_providers import (
    LogDiscoveryProviderABC,
    ServerScanProviderABC,
    register_log_discovery_provider,
    register_server_scan_provider,
)
from formbridge.protocols.preview_formatter import register_preview_formatter
from formbridge.utils.preview_formatters import (
    check_enabled_field,
    resolve_preview_label,
)
from formbridge.services.service_registry import ServiceRegistry
from formbridge.services.zmq_server_scan_service import ZMQServerScanService
from pycodify import Assignment, SourceDocument, generate_python_source
from pyqt_reactive.dialogs.group_by_selector_dialog import GroupBySelectorDialog
from zmqruntime.execution.logs import ExecutionWorkerLogObservation
from arraypipe.config.pipeline_config import get_all_streaming_ports
from arraypipe.config.streaming_config_base import PartitionFilterConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.qt.dialogs.function_selector_dialog import FunctionSelectorDialog
from arraypipe.runtime.log_files import (
    classify_log_file,
    discover_logs,
    get_current_log_file_path,
)
from abc import ABC
from types import FunctionType
from formbridge.services.function_pattern_code_document import (
    FunctionPatternCodeDocumentService,
    FunctionPatternValue,
)
from metaclass_registry import AutoRegisterMeta
from metaclass_registry.strategies import NominalTypeStrategyFamilyMixin
from python_introspect import AnnotatedDataclassValidationMixin
from arraypipe.array_callable.function_step_document import (
    FunctionStepDocument,
)
from arraypipe.config.config_document import parse_config_document, render_config_document
from arraypipe.io.pipeline_document import PipelineDocument, PipelineDocumentCodec
from arraypipe.session.code_document import DatasetManagerOrchestratorCodePayload
from arraypipe.array_steps.function_step import FunctionStep



DeclarationT = TypeVar("DeclarationT")

class CodeDocumentNormalizationStrategy(
    NominalTypeStrategyFamilyMixin,
    ABC,
    Generic[DeclarationT],
    metaclass=AutoRegisterMeta,
):
    """Normalize source through the authority owned by its declaration type."""

    @classmethod
    def for_declaration_type(
        cls,
        declaration_type: type[DeclarationT],
    ) -> CodeDocumentNormalizationStrategy[DeclarationT]:
        strategy_types = cls.strategy_types_for_nominal_type(declaration_type)
        if not strategy_types:
            raise TypeError(
                "Code normalization has no registered strategy for declaration type "
                f"{declaration_type.__module__}.{declaration_type.__qualname__}."
            )
        return strategy_types[0]()

    @abstractmethod
    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        """Render source through the declaration authority being edited."""
        raise NotImplementedError

class PipelineDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[PipelineDocument]):
    value_type = PipelineDocument

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[PipelineDocument],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return PipelineDocumentCodec.render(
            PipelineDocumentCodec.from_source(source),
            clean_mode=clean_mode,
        )

class StepDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[FunctionStep | FunctionStepDocument]):
    value_type = (FunctionStep, FunctionStepDocument)

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[FunctionStep | FunctionStepDocument],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return FunctionStepDocument.from_validated_source(source).render(
            clean_mode=clean_mode,
        )

class ConfigDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[AnnotatedDataclassValidationMixin]):
    value_type = AnnotatedDataclassValidationMixin

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[AnnotatedDataclassValidationMixin],
        clean_mode: bool,
    ) -> str:
        config = parse_config_document(
            source,
            expected_config_type=declaration_type,
        )
        return render_config_document(
            config,
            expected_config_type=declaration_type,
            clean_mode=clean_mode,
        )

class SourceDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[SourceDocument]):
    value_type = SourceDocument

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[SourceDocument],
        clean_mode: bool,
    ) -> str:
        return declaration_type.from_source(source).to_source(clean_mode=clean_mode)


class CustomFunctionDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[object]):
    value_type = FunctionType

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[object],
        clean_mode: bool,
    ) -> str:
        del declaration_type, clean_mode
        compile(source, "<custom-function-document>", "exec")
        return source

class FunctionPatternDocumentNormalizationStrategy(
    CustomFunctionDocumentNormalizationStrategy
):
    value_type = FunctionPatternValue

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[object],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        service = FunctionPatternCodeDocumentService()
        return service.generate_complete_function_pattern_code(
            service.pattern_from_source(source),
            clean_mode=clean_mode,
        )

class DatasetManagerDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy[DatasetManagerOrchestratorCodePayload]):
    value_type = DatasetManagerOrchestratorCodePayload

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DatasetManagerOrchestratorCodePayload],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return DatasetManagerOrchestratorCodePayload.render(
            DatasetManagerOrchestratorCodePayload.from_source(source),
            clean_mode=clean_mode,
        )

def format_partition_filter_config(
    config: PartitionFilterConfig,
    _config_attr: str,
) -> str | None:
    """Project one partition-filter declaration into its compact preview text."""
    if not check_enabled_field(config):
        return None

    label = resolve_preview_label(config)
    if label is None:
        raise TypeError(f"{type(config).__name__} has no preview-label declaration")

    partition_filter = config.partition_filter
    if partition_filter is None:
        return config.unfiltered_preview_label(label.label)

    if isinstance(partition_filter, list):
        item_display = str(len(partition_filter))
    else:
        item_display = str(partition_filter)

    return f"{label.label}{config.partition_filter_mode.preview_prefix}{item_display}"


DeclarationT = TypeVar("DeclarationT")


class ArraypipeCodegenProvider(CodegenProviderABC):
    """Render values with pycodify and normalize through their document codecs."""

    def render_assignment(
        self,
        value: object,
        *,
        assignment_name: str,
        header: str,
        clean_mode: bool,
    ) -> str:
        return generate_python_source(
            Assignment(assignment_name, value),
            header=header,
            clean_mode=clean_mode,
        )

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:

        return CodeDocumentNormalizationStrategy.for_declaration_type(
            declaration_type
        ).normalize_source(
            source,
            declaration_type=declaration_type,
            clean_mode=clean_mode,
        )


@dataclass
class ArrayPipeFormGenConfig(FormGenConfig):
    """Application-derived pyqt-reactive FormGenConfig defaults."""

    log_dir: str | None = None
    log_prefixes: list[str] = field(
        default_factory=lambda: [f"{Application.active().name}_"]
    )
    log_root_logger_name: str | None = field(
        default_factory=lambda: Application.active().name
    )
    performance_logger_name: str = field(
        default_factory=lambda: f"{Application.active().name}.performance"
    )
    performance_log_filename: str = "performance.log"
    path_cache_file: str | None = None
    external_editor_env_var: str = field(
        default_factory=lambda: f"{Application.active().name.upper()}_USE_EXTERNAL_EDITOR"
    )


class ArrayPipeLogDiscoveryProvider(LogDiscoveryProviderABC):
    """Adapter for ArrayPipe log discovery utilities."""

    def __init__(self, config_provider: Callable[[], BaseUIConfig]) -> None:
        self._config_provider = config_provider

    def get_current_log_path(self) -> Path:
        return Path(get_current_log_file_path())

    def discover_logs(
        self,
        base_log_path: str | None = None,
        include_main_log: bool = True,
        log_directory: Path | None = None,
    ) -> list[LogFileInfo]:
        if log_directory is None:
            log_directory = self._config_provider().logging.resolved_log_directory()
        return discover_logs(
            base_log_path=base_log_path,
            include_main_log=include_main_log,
            log_directory=log_directory,
        )


class ArrayPipeServerScanProvider(ServerScanProviderABC):
    """Scan ArrayPipe ZMQ servers for execution and worker log paths."""

    def __init__(
        self,
        config_provider: Callable[[], CheckoutZMQConfig],
    ) -> None:
        self._config_provider = config_provider

    def scan_for_server_logs(self) -> list[LogFileInfo]:
        config = self._config_provider()
        discovered: list[LogFileInfo] = []
        ports_to_scan = (
            config.default_port,
            *get_all_streaming_ports(num_ports_per_type=config.ports_per_server_type),
        )

        scan_service = ZMQServerScanService(
            config=config,
            host=config.client_host,
            transport_mode=config.transport_mode,
            timeout_ms=config.server_scan_timeout_ms,
        )
        for pong in scan_service.scan_ports(ports_to_scan).responses:
            if pong.log_file_path:
                log_path = Path(pong.log_file_path)
                if log_path.exists():
                    log_info = classify_log_file(log_path, None, False)
                    discovered.append(
                        replace(
                            log_info,
                            process_identity=pong.process_identity,
                        )
                    )
                for worker_log in ExecutionWorkerLogObservation.discover(
                    log_path.parent,
                    running_executions=pong.running_executions,
                    workers=pong.workers,
                ):
                    worker_log_info = classify_log_file(
                        worker_log.path,
                        None,
                        False,
                    )
                    discovered.append(
                        replace(
                            worker_log_info,
                            process_identity=worker_log.process_identity,
                        )
                    )
        return discovered


class ArrayPipeComponentSelectionProvider(ComponentSelectionProviderABC):
    """Component selection provider backed by the running dataset manager."""

    def __init__(self, dataset_manager_type: type) -> None:
        super().__init__()
        self._dataset_manager_type = dataset_manager_type

    def _get_dataset_manager(self):
        return ServiceRegistry.get(self._dataset_manager_type)

    def _get_current_orchestrator(self) -> PipelineOrchestrator | None:
        dataset_manager = self._get_dataset_manager()
        if dataset_manager is None or not dataset_manager.session.current_scope_id:
            return None

        orchestrator = PipelineOrchestrator.registered_at(
            dataset_manager.session.current_scope_id
        )
        if orchestrator is None:
            return None
        return orchestrator.state.initialized_orchestrator(orchestrator)

    def is_grouped(self, group_by: type[Grouping]) -> bool:
        return bool(group_by.grouping_axes())

    def grouping_label(self, group_by: type[Grouping]) -> str:
        return group_by.name.replace("_", " ").title()

    def grouping_overlaps_variable_components(
        self,
        group_by: type[Grouping],
        variable_components: Iterable[type[Axis]],
    ) -> bool:
        variable = tuple(variable_components)
        return any(axis in variable for axis in group_by.grouping_axes())

    @staticmethod
    def _grouping_axis(group_by: type[Grouping]) -> type[Axis]:
        (axis,) = group_by.grouping_axes()
        return axis

    def has_components_available(self, group_by: type[Grouping]) -> bool:
        """Check if components are available without fetching them all."""
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return False
        return bool(orchestrator.get_component_keys(self._grouping_axis(group_by)))

    def get_component_keys(self, group_by: type[Grouping]) -> list[str]:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            raise RuntimeError(
                "Component selection requires an initialized orchestrator."
            )
        return orchestrator.get_component_keys(self._grouping_axis(group_by))

    def get_component_display_name(
        self, group_by: type[Grouping], component_key: str
    ) -> str | None:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return None
        return orchestrator.metadata_cache.get_component_metadata(
            self._grouping_axis(group_by), component_key
        )

    def select_components(
        self,
        available_components: Iterable[str],
        selected_components: Iterable[str],
        group_by: Any,
        parent: Any | None = None,
        **context: Any,
    ) -> list[str] | None:
        del context
        return GroupBySelectorDialog.select_components(
            available_components=list(available_components),
            selected_components=list(selected_components),
            group_by=group_by,
            group_label=self.grouping_label(group_by),
            metadata_lookup=self.get_component_display_name,
            parent=parent,
        )


class ArrayPipeFunctionSelectionProvider(FunctionSelectionProviderABC):
    """Function selection provider backed by ArrayPipe's FunctionSelectorDialog."""

    def __init__(
        self,
        function_catalog: ZMQFunctionCatalogService,
    ) -> None:
        self.function_catalog = function_catalog

    def select_function(
        self,
        parent: Any | None = None,
        **context: Any,
    ) -> Callable | None:
        del context
        return FunctionSelectorDialog.select_function(
            self.function_catalog,
            parent=parent,
        )


def register_arraypipe_reactor_providers(
    ui_config_provider: Callable[[], BaseUIConfig],
    *,
    function_catalog_service: ZMQFunctionCatalogService,
    dataset_manager_type: type,
    jedi_project_paths: Iterable[str | Path] = (),
) -> None:
    """Register all ArrayPipe providers with formbridge / pyqt-reactive."""
    app = Application.active()
    config = ArrayPipeFormGenConfig(
        path_cache_file=str(app.xdg_paths().data_file("path_cache.json")),
        log_dir=str(ui_config_provider().logging.resolved_log_directory()),
    )
    if jedi_project_paths:
        config.jedi_project_paths = [str(path) for path in jedi_project_paths]

    set_form_config(config)

    register_codegen_provider(ArraypipeCodegenProvider())
    register_log_discovery_provider(ArrayPipeLogDiscoveryProvider(ui_config_provider))
    register_server_scan_provider(
        ArrayPipeServerScanProvider(lambda: ui_config_provider().zmq)
    )
    register_component_selection_provider(
        ArrayPipeComponentSelectionProvider(dataset_manager_type)
    )
    register_function_selection_provider(
        ArrayPipeFunctionSelectionProvider(function_catalog_service)
    )
    register_preview_formatter(PartitionFilterConfig, format_partition_filter_config)


logger = logging.getLogger(__name__)


class ArrayPipeQtApp(QApplication):
    """Generic PySide6 QApplication managing global ObjectState and main window lifecycle.

    Applications subclass this class to bind their main window, dataset manager,
    UI config type, branding icon, and optional organization metadata.
    """

    main_window_class: ClassVar[type] = ArrayPipeMainWindow
    dataset_manager_type: ClassVar[type] = ArrayPipeDatasetManagerWidget
    ui_config_type: ClassVar[type[BaseUIConfig]] = BaseUIConfig
    organization_name: ClassVar[str | None] = None
    organization_domain: ClassVar[str | None] = None

    def __init__(
        self,
        argv: list[str],
        *,
        runtime_context: QtGuiRuntimeContext,
    ) -> None:
        super().__init__(argv)

        def _qt_message_handler(msg_type, context, message) -> None:
            del msg_type, context
            if "QTextCursor::setPosition" in message:
                logger.warning("Qt: %s", message)

        qInstallMessageHandler(_qt_message_handler)

        active_app = Application.active()
        self.setApplicationName(active_app.__name__)
        self.setApplicationVersion(active_app.version)
        if self.organization_name is not None:
            self.setOrganizationName(self.organization_name)
        if self.organization_domain is not None:
            self.setOrganizationDomain(self.organization_domain)

        self.runtime_context = runtime_context

        self.function_catalog_service = ZMQFunctionCatalogService(
            lambda: self.runtime_context.ui_config.zmq,
        )

        self.storage_registry = storage_registry
        self.file_manager = FileManager(self.storage_registry)

        self.main_window = None
        self._startup_readiness: MainWindowStartupReadiness | None = None

        self._previous_exception_hook = sys.excepthook
        self.setup_application()

        self._scroll_filter = install_shift_wheel_scrolling(self)
        logger.debug("Installed global Shift+Wheel horizontal scrolling")
        logger.info("%s PySide6 application initialized", active_app.display_name)

    @property
    def ui_config(self) -> BaseUIConfig:
        return self.runtime_context.ui_config

    def application_icon(self) -> QIcon | None:
        """Optional application window icon installed during startup."""
        return None

    def jedi_project_paths(self) -> Iterable[str | Path]:
        """Optional Python paths supplied to FormGenConfig for Jedi completion."""
        return ()

    def setup_application(self) -> None:
        """Setup application-wide services, ObjectState roots, and providers."""

        def init_storage_registry_background() -> None:
            ensure_storage_registry()
            logger.info("Storage registry initialized in background")

        spawn_thread_with_context(
            init_storage_registry_background,
            name="storage-registry-init",
        )
        logger.info("Storage registry initialization started in background")

        set_global_config(GlobalPipelineConfig, self.runtime_context.pipeline_runtime)

        global_state = ObjectState(
            object_instance=self.runtime_context.pipeline_runtime,
            scope_id="",
        )
        ObjectStateRegistry.register(global_state, _skip_snapshot=True)

        ui_state = ObjectState(
            object_instance=self.ui_config,
            scope_id=self.ui_config_type.object_state_scope_id(),
        )
        ObjectStateRegistry.register(ui_state, _skip_snapshot=True)

        logger.info(
            "Global configuration context established for lazy dataclass resolution"
        )

        register_arraypipe_reactor_providers(
            lambda: self.runtime_context.ui_config,
            function_catalog_service=self.function_catalog_service,
            dataset_manager_type=self.dataset_manager_type,
            jedi_project_paths=self.jedi_project_paths(),
        )

        icon = self.application_icon()
        if icon is not None:
            self.setWindowIcon(icon)

        sys.excepthook = self.handle_exception

    def create_main_window(self):
        """Create and connect the application's main window."""
        if self.main_window is None:
            self.main_window = self.main_window_class(
                runtime_context=self.runtime_context,
                function_catalog_service=self.function_catalog_service,
            )
            self.main_window.config_changed.connect(self.on_config_changed)
            self.main_window.ui_config_changed.connect(self.on_ui_config_changed)

        return self.main_window

    def show_main_window(
        self,
        *,
        on_deferred_initialization_complete: Callable[[], None] | None = None,
        on_deferred_initialization_failed: (
            Callable[[BaseException], None] | None
        ) = None,
    ) -> None:
        """Show the main window and schedule its authoritative ready boundary."""
        if self.main_window is None:
            self.create_main_window()

        startup_readiness = MainWindowStartupReadiness(
            self.main_window,
            on_ready=on_deferred_initialization_complete,
            on_failure=on_deferred_initialization_failed,
        )
        self._startup_readiness = startup_readiness
        self.main_window.show()
        self.main_window.raise_()
        self.main_window.activateWindow()

        def _run_deferred_initialization() -> None:
            try:
                self.main_window.deferred_initialization()
                startup_readiness.deferred_initialization_complete()
            except Exception as error:
                startup_readiness.fail(error)

        QtCore.QTimer.singleShot(100, _run_deferred_initialization)

    def on_config_changed(self, new_config: GlobalPipelineConfig) -> None:
        """Handle global pipeline configuration updates."""
        self.runtime_context = self.runtime_context.with_pipeline_runtime(new_config)
        logger.info("Global configuration updated")

    def on_ui_config_changed(self, new_config: BaseUIConfig) -> None:
        """Handle process UI configuration updates."""
        self.runtime_context = self.runtime_context.with_ui_config(new_config)
        logger.info("UI configuration updated")

    def handle_exception(self, exc_type, exc_value, exc_traceback) -> None:
        """Handle uncaught exceptions with a user-visible dialog when possible."""
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.critical(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

        error_msg = f"An unexpected error occurred:\n\n{exc_type.__name__}: {exc_value}"

        if self.main_window:
            QMessageBox.critical(self.main_window, "Unexpected Error", error_msg)
        else:
            raise RuntimeError(
                "Uncaught exception occurred but no main window available for error dialog"
            )

    def run(
        self,
        *,
        on_main_window_ready: Callable[[], None] | None = None,
        on_startup_failure: Callable[[BaseException], None] | None = None,
    ) -> int:
        """Show the main window, run the Qt event loop, and clean up cleanly."""
        startup_complete = False

        def _startup_ready() -> None:
            nonlocal startup_complete
            self.main_window.start_background_services()
            startup_complete = True
            if on_main_window_ready is not None:
                on_main_window_ready()

        def _startup_failed(error: BaseException) -> None:
            if on_startup_failure is not None:
                on_startup_failure(error)
            self.exit(1)

        try:
            self.show_main_window(
                on_deferred_initialization_complete=_startup_ready,
                on_deferred_initialization_failed=_startup_failed,
            )
            exit_code = self.exec()
            self.cleanup()
            return exit_code
        except Exception as error:
            logger.exception("Error during application run")
            if not startup_complete and on_startup_failure is not None:
                on_startup_failure(error)
            self.cleanup()
            return 1

    def cleanup(self) -> None:
        """Clean up application resources and restore sys.excepthook."""
        try:
            logger.info("Starting application cleanup...")
            self.processEvents()

            if self.main_window is not None:
                if not self.main_window.isHidden():
                    self.main_window.close()
                self.main_window.deleteLater()
                self.main_window = None

            self.function_catalog_service.close()
            self.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            gc.collect()
            logger.info("Application cleanup completed")
        except Exception as error:
            logger.warning("Error during application cleanup: %s", error)
        finally:
            if sys.excepthook == self.handle_exception:
                sys.excepthook = self._previous_exception_hook


logger = logging.getLogger(__name__)


class StartupReadinessState:
    """One state of the main-window readiness boundary; each owns its transitions.

    The base answers every event by staying put.
    """

    @staticmethod
    def deferred_initialization_complete(readiness: MainWindowStartupReadiness) -> None:
        return None

    @staticmethod
    def painted(readiness: MainWindowStartupReadiness) -> None:
        return None

    @staticmethod
    def report_painted_ready(readiness: MainWindowStartupReadiness) -> None:
        return None

    @staticmethod
    def fail(readiness: MainWindowStartupReadiness, error: BaseException) -> None:
        readiness._finish()
        readiness._report_failure(error)


class WaitingForDeferredInitialization(StartupReadinessState):
    @staticmethod
    def deferred_initialization_complete(readiness: MainWindowStartupReadiness) -> None:
        readiness._state = WaitingForInitializedPaint
        readiness._main_window.update()


class WaitingForInitializedPaint(StartupReadinessState):
    @staticmethod
    def painted(readiness: MainWindowStartupReadiness) -> None:
        readiness._state = PaintCompletionQueued
        QtCore.QTimer.singleShot(0, readiness._report_painted_ready)


class PaintCompletionQueued(StartupReadinessState):
    @staticmethod
    def report_painted_ready(readiness: MainWindowStartupReadiness) -> None:
        readiness._finish()
        logger.info("Main window painted and ready")
        readiness._report_ready()


class StartupReadinessFinished(StartupReadinessState):
    @staticmethod
    def fail(readiness: MainWindowStartupReadiness, error: BaseException) -> None:
        return None


class MainWindowStartupReadiness(QtCore.QObject):
    """Report readiness only after initialized main-window content is painted."""

    def __init__(
        self,
        main_window,
        *,
        on_ready: Callable[[], None] | None,
        on_failure: Callable[[BaseException], None] | None,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._on_ready = on_ready
        self._on_failure = on_failure
        self._state: type[StartupReadinessState] = WaitingForDeferredInitialization
        main_window.installEventFilter(self)

    def deferred_initialization_complete(self) -> None:
        """Arm readiness for the first paint containing deferred UI state."""
        self._state.deferred_initialization_complete(self)

    def fail(self, error: BaseException) -> None:
        """Terminate the readiness boundary with its originating failure."""
        self._state.fail(self, error)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self._main_window and event.type() == QtCore.QEvent.Type.Close:
            self._finish()
            return super().eventFilter(watched, event)
        if watched is self._main_window and event.type() == QtCore.QEvent.Type.Paint:
            self._state.painted(self)
        return super().eventFilter(watched, event)

    def _report_painted_ready(self) -> None:
        self._state.report_painted_ready(self)

    def _report_failure(self, error: BaseException) -> None:
        if self._on_failure is not None:
            self._on_failure(error)

    def _report_ready(self) -> None:
        if self._on_ready is None:
            return
        try:
            self._on_ready()
        except Exception as error:
            if self._on_failure is None:
                raise
            self._on_failure(error)

    def _finish(self) -> None:
        self._state = StartupReadinessFinished
        self._main_window.removeEventFilter(self)
        self.setParent(None)
