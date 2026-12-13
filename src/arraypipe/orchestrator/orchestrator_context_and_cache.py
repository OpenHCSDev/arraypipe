"""Context construction, workspace metadata, and component-key cache base for PipelineOrchestrator."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from polystore.filemanager import FileManager
from polystore.metadata_writer import get_subdirectory_name

from arraypipe.axes.alias_property import AliasProperty
from arraypipe.axes.axis_declarations import Axis, AxisFamily, GroupingDeclaration
from arraypipe.config.pipeline_config import (
    GlobalPipelineConfig,
    SourceBindingsConfig,
    TiffConfig,
    source_bindings_defaults_to_base,
)
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.context.processing_context import CompilingContext
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.dataset_sources.workspace_metadata_generator import (
    WorkspaceMetadataGenerator,
)
from arraypipe.execution.orchestrator_states import OrchestratorState
from arraypipe.execution.viewer_contract_types import (
    StreamingVisualizerProvider,
    ViewerPersistenceMode,
)
from arraypipe.pipeline.compilation_coordinator import (
    CompilationOrchestratorPort,
    InitializedOrchestratorInputs,
)
from arraypipe.progress.types import ProgressExecutionContext
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
)
from arraypipe.source.source_workspace_projection_cache import (
    WorkspaceSourceProjections,
)
from arraypipe.util.metadata_cache import MetadataCache
from arraypipe.util.post_execute import PostExecuteHook

logger = logging.getLogger(__name__)


class OrchestratorContextAndCacheMixin(CompilationOrchestratorPort):
    """Dataset identity, compiling-context factory, metadata, and axis-key cache."""

    _dataset_root: Optional[Path] = None
    _dataset_root_frozen: bool = False
    state: AliasProperty[type[OrchestratorState]] = AliasProperty("_state")

    execution_id: str
    transport_config: CheckoutZMQConfig
    workspace_path: Optional[Union[str, Path]]
    selected_pipeline_path: Path | None
    filemanager: FileManager
    input_dir: Optional[Path]
    source_handler: Optional[DatasetSource]
    _initialized: bool
    _state: type[OrchestratorState]
    _component_keys_cache: Dict[type[Axis], List[str]]
    metadata_cache: MetadataCache
    _visualizers: dict[tuple[object, int], Any]

    @property
    def dataset_root(self) -> Optional[Path]:
        """Execution dataset root for this orchestrator."""

        return self._dataset_root

    @dataset_root.setter
    def dataset_root(self, value: Optional[Path]) -> None:
        """Set the dataset root until the orchestrator freezes execution identity."""

        if self._dataset_root_frozen:
            stack_trace = "".join(traceback.format_stack())
            error_msg = (
                f"🚫 IMMUTABLE DATASET_ROOT VIOLATION: Cannot modify dataset_root after freezing!\n"
                f"Current value: {self._dataset_root}\n"
                f"Attempted new value: {value}\n"
                f"Stack trace:\n{stack_trace}"
            )
            logger.error(error_msg)
            raise AttributeError(error_msg)
        self._dataset_root = value

    def progress_context(self) -> ProgressExecutionContext:
        """The execution this orchestrator's progress events report on."""

        return ProgressExecutionContext(
            execution_id=self.execution_id,
            subject_id=str(self.dataset_root),
        )

    def get_or_create_visualizer(self, config: StreamingConfig, vis_config=None):
        """
        Get existing visualizer or create a new one for the given config.

        This method is shared between pipeline execution and image browser to avoid
        duplicating viewer instances. Viewers are tracked by (backend_name, port) key.
        """

        key = (config.viewer_family, config.port)
        persistence_mode = ViewerPersistenceMode.from_flag(config.persistent)

        viewer = StreamingVisualizerProvider.active().get_or_create_visualizer(
            filemanager=self.filemanager,
            config=config,
            visualizer_config=vis_config,
            transport_config=self.transport_config,
            fresh=persistence_mode.execution_session_owns_process,
            ready_timeout=30.0,
        )

        self._visualizers[key] = viewer
        return viewer

    def is_initialized(self) -> bool:
        return self._initialized

    def require_dataset_root(self) -> Path:
        """Return the bound dataset root path or fail loud if unset."""
        if self.dataset_root is None:
            raise RuntimeError("PipelineOrchestrator dataset_root is not set.")
        return self.dataset_root

    def require_initialized_inputs(self) -> InitializedOrchestratorInputs:
        """Return validated initialized paths and source handler for compilation."""
        dataset_root = self.require_dataset_root()
        if self.input_dir is None:
            raise RuntimeError("PipelineOrchestrator input_dir is not initialized.")
        if self.source_handler is None:
            raise RuntimeError(
                "PipelineOrchestrator source_handler is not initialized."
            )
        return InitializedOrchestratorInputs(
            dataset_root=dataset_root,
            input_dir=self.input_dir,
            source_handler=self.source_handler,
        )

    def _ensure_workspace_metadata(self, resolved_config: GlobalPipelineConfig) -> None:
        """Ensure complete workspace metadata exists for the dataset."""
        initialized = self.require_initialized_inputs()
        source_role = initialized.source_handler.source_selection_role()
        source_role.run_local_metadata_initialization(
            lambda: self._create_local_workspace_metadata(resolved_config)
        )

    def _create_local_workspace_metadata(
        self, resolved_config: GlobalPipelineConfig
    ) -> None:
        initialized = self.require_initialized_inputs()
        subdir_name = get_subdirectory_name(
            initialized.input_dir, initialized.dataset_root
        )

        context = self.create_context(
            axis_id="metadata_init", resolved_config=resolved_config
        )

        backend = initialized.source_handler.get_primary_backend(
            initialized.dataset_root, self.filemanager
        )
        logger.debug(f"Using backend '{backend}' for metadata extraction")

        generator = WorkspaceMetadataGenerator(self.filemanager)
        generator.create_metadata(
            context,
            str(initialized.input_dir),
            backend,
            is_main=True,
            dataset_root=str(initialized.dataset_root),
            sub_dir=subdir_name,
            skip_if_complete=True,
        )

    def create_context(
        self, axis_id: str, *, resolved_config: GlobalPipelineConfig | None = None
    ) -> CompilingContext:
        """Start compiling the context of one multiprocessing-axis value."""
        if not self.is_initialized():
            raise RuntimeError(
                "Orchestrator must be initialized before calling create_context()."
            )
        if not axis_id:
            raise ValueError("Axis identifier must be provided.")
        if self.input_dir is None:
            raise RuntimeError(
                "Orchestrator input_dir is not set; initialize orchestrator first."
            )

        effective_config = (
            self.get_effective_config() if resolved_config is None else resolved_config
        )
        context = CompilingContext(
            axis_id=axis_id,
            filemanager=self.filemanager,
            tiff_config=effective_config.require_section(TiffConfig),
            post_execute_hooks=PostExecuteHook.bind_all(effective_config),
            transport_config=self.transport_config,
        )
        context.source_handler = self.source_handler
        context.input_dir = self.input_dir
        context.workspace_path = (
            None if self.workspace_path is None else Path(self.workspace_path)
        )
        context.dataset_root = self.dataset_root

        metadata_dict = {}
        for component in AxisFamily.active().axes:
            cached_metadata = self.metadata_cache.get_cached_metadata(component)
            if cached_metadata:
                metadata_dict[component] = cached_metadata
        context.metadata_cache = metadata_dict

        return context

    def source_workspace_projection(
        self, *, resolved_config: GlobalPipelineConfig | None = None
    ) -> VirtualWorkspaceSourceProjection:
        """Return the canonical resolved source state for the initialized dataset."""
        if not self.is_initialized():
            raise RuntimeError(
                "Orchestrator must be initialized before source workspace inspection."
            )
        if self.dataset_root is None or self.source_handler is None:
            raise RuntimeError("Orchestrator source workspace is not available.")

        dataset_root = Path(self.dataset_root)

        projection = WorkspaceSourceProjections.from_dataset_metadata(
            dataset_root=dataset_root,
            metadata_handler=self.source_handler.metadata_handler,
            filemanager=self.filemanager,
            source_bindings=source_bindings_defaults_to_base(
                (
                    self.get_effective_config()
                    if resolved_config is None
                    else resolved_config
                ).require_section(SourceBindingsConfig)
            ),
        ).projection_if_available()
        if projection is not None:
            return projection
        return VirtualWorkspaceSourceProjection.empty(dataset_root)

    def get_component_keys(
        self,
        component: type[GroupingDeclaration],
        component_filter: Optional[List[Union[str, int]]] = None,
        *,
        resolved_config: GlobalPipelineConfig | None = None,
    ) -> List[str]:
        """Return the discovered values of one declared axis."""
        if not self.is_initialized():
            raise RuntimeError(
                "Orchestrator must be initialized before getting component keys."
            )

        grouping_axes = component.grouping_axes()
        if len(grouping_axes) != 1:
            raise ValueError(f"Cannot get component keys for {component!r}")
        (axis,) = grouping_axes

        effective_config = (
            self.get_effective_config() if resolved_config is None else resolved_config
        )
        source_bindings = source_bindings_defaults_to_base(
            effective_config.require_section(SourceBindingsConfig)
        )
        component_name = axis.name

        cached_metadata = self.metadata_cache.get_cached_metadata(axis)
        if source_bindings.source_filter_declarations:
            all_components = list(
                self.source_workspace_projection(
                    resolved_config=effective_config
                ).component_values(axis)
            )
        elif cached_metadata:
            all_components = list(cached_metadata.keys())
            logger.debug(
                f"Using metadata cache for {component_name}: {len(all_components)} components"
            )
        else:
            all_components = self._component_keys_cache[axis]

            if not all_components:
                logger.warning(
                    f"No {component_name} values found in input directory: {self.input_dir}"
                )
                return []

            logger.debug(
                f"Using filename parsing cache for {axis.name}: {len(all_components)} components"
            )

        if component_filter:
            str_component_filter = {str(c) for c in component_filter}
            selected_components = [
                comp for comp in all_components if comp in str_component_filter
            ]
            if not selected_components:
                logger.warning(
                    f"No {component_name} values from {all_components} match the filter: {component_filter}"
                )
            return selected_components
        return all_components

    def cache_component_keys(
        self, components: Optional[List[type[Axis]]] = None
    ) -> None:
        """Pre-compute and cache component keys for fast access using single-pass parsing."""
        if not self.is_initialized():
            raise RuntimeError(
                "Orchestrator must be initialized before caching component keys."
            )
        initialized = self.require_initialized_inputs()

        if components is None:
            components = list(AxisFamily.active().axes)

        logger.info(
            f"Caching component keys for: {[comp.name for comp in components]}"
        )

        try:
            axis_values = initialized.source_handler.axis_values(
                initialized.input_dir, self.filemanager, components
            )
        except Exception as e:
            logger.error(
                f"Error listing files or parsing filenames from {initialized.input_dir}: {e}",
                exc_info=True,
            )
            axis_values = {component: [] for component in components}

        for component, values in axis_values.items():
            self._component_keys_cache[component] = values
            if not values:
                logger.warning(
                    f"No {component.name} values found in input directory: {initialized.input_dir}"
                )

        logger.info(
            f"Component key caching complete. Cached {len(axis_values)} axes in single pass."
        )

    def for_orchestrator_dataset_pipeline_request(self, scope_id: str) -> None:
        """Handle orchestrator presence for dataset_pipeline_request."""
        if self.dataset_root is None:
            raise RuntimeError(
                f"PipelineOrchestrator for {scope_id!r} has no execution root."
            )

    def selected_pipeline_path_or(self, pipeline_path: Path | str | None) -> str | Path | None:
        """Handle orchestrator presence for dataset_pipeline_request."""
        if self.selected_pipeline_path is not None:
            return str(self.selected_pipeline_path)
        return pipeline_path
