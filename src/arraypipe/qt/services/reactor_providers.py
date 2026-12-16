"""Domainless ArrayPipe adapters for pyqt-reactive host contracts."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

from arraypipe.authoring.code_document_normalization import CodeDocumentNormalizationStrategy
from arraypipe.axes.axis_declarations import Axis, GroupingDeclaration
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
from pycodify import Assignment, generate_python_source
from pyqt_reactive.dialogs.group_by_selector_dialog import GroupBySelectorDialog
from zmqruntime.execution.logs import ExecutionWorkerLogObservation

from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.config.pipeline_config import get_all_streaming_ports
from arraypipe.config.streaming_config_base import PartitionFilterConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.qt.config import BaseUIConfig
from arraypipe.qt.dialogs.function_selector_dialog import FunctionSelectorDialog
from arraypipe.runtime.log_files import (
    classify_log_file,
    discover_logs,
    get_current_log_file_path,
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


class OrchestratorComponentSelectionProvider(ComponentSelectionProviderABC):
    """Discover grouping values and display names from the host orchestrator."""

    @abstractmethod
    def _get_current_orchestrator(self) -> PipelineOrchestrator | None:
        """Return the host's initialized orchestrator, or None when unavailable."""

    def is_grouped(self, group_by: type[GroupingDeclaration]) -> bool:
        return bool(group_by.grouping_axes())

    def grouping_label(self, group_by: type[GroupingDeclaration]) -> str:
        return group_by.name.replace("_", " ").title()

    def grouping_overlaps_variable_components(
        self,
        group_by: type[GroupingDeclaration],
        variable_components: Iterable[type[Axis]],
    ) -> bool:
        variable = tuple(variable_components)
        return any(axis in variable for axis in group_by.grouping_axes())

    @staticmethod
    def _grouping_axis(group_by: type[GroupingDeclaration]) -> type[Axis]:
        (axis,) = group_by.grouping_axes()
        return axis

    def has_components_available(self, group_by: type[GroupingDeclaration]) -> bool:
        """Check if components are available without fetching them all."""
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return False
        return bool(orchestrator.get_component_keys(self._grouping_axis(group_by)))

    def get_component_keys(self, group_by: type[GroupingDeclaration]) -> list[str]:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            raise RuntimeError(
                "Component selection requires an initialized orchestrator."
            )
        return orchestrator.get_component_keys(self._grouping_axis(group_by))

    def get_component_display_name(
        self, group_by: type[GroupingDeclaration], component_key: str
    ) -> str | None:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return None
        return orchestrator.metadata_cache.get_component_metadata(
            self._grouping_axis(group_by), component_key
        )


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


class ArrayPipeComponentSelectionProvider(OrchestratorComponentSelectionProvider):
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
