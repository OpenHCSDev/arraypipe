"""Consolidated orchestrator module for ArrayPipe.

This module provides a unified PipelineOrchestrator class that implements
a two-phase (compile-all-then-execute-all) pipeline execution model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from objectstate.object_state import ObjectState
from objectstate.object_state_registry import ObjectStateRegistry
from polystore.base import (
    ensure_storage_registry,
    storage_registry as global_storage_registry,
)
from polystore.constants import Backend
from polystore.filemanager import FileManager
from polystore.zarr import ZarrStorageBackend
from python_introspect import project_dataclass

from arraypipe.application import ACTIVE_APPLICATION_ZMQ_CONFIG
from arraypipe.axes.axis_declarations import Axis, AxisFamily
from arraypipe.config.pipeline_config import (
    GlobalPipelineConfig,
    PipelineConfig,
)
from arraypipe.dataset_sources.source_bindings_config import (
    SourceBindingsConfig,
    source_bindings_defaults_to_base,
)
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.context.processing_context import CompiledContext
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.debug.debug_execution_policies import (
    DebugExecutionPolicy,
    NoOpDebugExecutionPolicy,
)
from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.execution.orchestrator_states import (
    OrchestratorCreated,
    OrchestratorInitFailed,
    OrchestratorReady,
    OrchestratorState,
)
from arraypipe.orchestrator.bundle_execution import (
    BundleExecutionRequest,
    execute_bundle_request,
)
from arraypipe.execution.cancellation import ExecutionCancellationAuthority
from arraypipe.orchestrator.execution_result import (
    ExecutionResult,
    RuntimeObservationMode,
)
from arraypipe.array_pipeline.compilation_coordinator import PipelineCompilationCoordinator
from arraypipe.progress.types import (
    LoggedProgressQueue,
    ProgressExecutionContext,
    ProgressQueue,
    set_progress_queue,
)
from arraypipe.source.source_binding_context import SourceBindingContext
from arraypipe.steps.abstract import AbstractStep
from arraypipe.util.metadata_cache import MetadataCache
from arraypipe.axes.alias_property import AliasProperty
from arraypipe.array_pipeline.compilation_coordinator import CompilationOrchestratorPort
from arraypipe.context.processing_context import CompilingContext
from arraypipe.axes.axis_declarations import GroupingDeclaration
from arraypipe.array_pipeline.compilation_coordinator import InitializedOrchestratorInputs
from arraypipe.util.post_execute import PostExecuteHook
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.execution.viewer_contract_types import StreamingVisualizerProvider
from arraypipe.config.pipeline_config import TiffConfig
from arraypipe.execution.viewer_contract_types import ViewerPersistenceMode
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.source.workspace_metadata_generator import WorkspaceMetadataGenerator
from arraypipe.source.source_workspace_projection_cache import WorkspaceSourceProjections
from polystore.metadata_writer import get_subdirectory_name
import traceback

logger = logging.getLogger(__name__)


class PipelineOrchestrator(CompilationOrchestratorPort):
    """
    Updated orchestrator supporting both global and per-orchestrator configuration.

    Global configuration: Updates all orchestrators (existing behavior)
    Per-orchestrator configuration: Affects only this orchestrator instance

    The orchestrator first compiles the pipeline for all specified axis values,
    creating frozen, immutable ProcessingContexts using `compile_pipelines()`.
    Then, it executes the (now stateless) pipeline definition against these contexts,
    potentially in parallel, using `execute_compiled_bundle()`.
    """

    # ObjectState delegation: when ObjectState stores this orchestrator, extract
    # editable parameters from pipeline_config (a dataclass) instead of the orchestrator.
    # This enables time-travel to track the orchestrator lifecycle while forms edit the config.
    _dataset_root: Optional[Path] = None
    _dataset_root_frozen: bool = False
    state: AliasProperty[type[OrchestratorState]] = AliasProperty("_state")
    execution_id: str
    transport_config: CheckoutZMQConfig
    workspace_path: Optional[Union[str, Path]]
    selected_pipeline_path: Path | None
    filemanager: FileManager
    _initialized: bool
    _component_keys_cache: Dict[type[Axis], List[str]]
    metadata_cache: MetadataCache
    _visualizers: dict[tuple[object, int], Any]
    __objectstate_delegate__ = "pipeline_config"

    def __init__(
        self,
        dataset_root: Union[str, Path],
        workspace_path: Optional[Union[str, Path]] = None,
        *,
        pipeline_config: Optional["PipelineConfig"] = None,
        resolved_config: GlobalPipelineConfig | None = None,
        storage_registry: Optional[Any] = None,
        selected_pipeline_path: Union[str, Path, None] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        transport_config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ):
        self._initialize_runtime_identity(
            dataset_root,
            workspace_path,
            pipeline_config=pipeline_config,
            selected_pipeline_path=selected_pipeline_path,
            transport_config=transport_config,
        )
        if storage_registry:
            self.registry = storage_registry
            logger.info("PipelineOrchestrator using provided StorageRegistry instance.")
        else:
            ensure_storage_registry()
            self.registry = global_storage_registry
            logger.info("PipelineOrchestrator using global StorageRegistry instance.")

        effective_config = (
            self.get_effective_config() if resolved_config is None else resolved_config
        )
        if AxisFamily.active().payload_spatial_rank > 0:
            zarr_backend_with_config = ZarrStorageBackend(effective_config.zarr_config)
            self.registry[Backend.ZARR.value] = zarr_backend_with_config
            logger.info(
                f"Orchestrator zarr backend configured with {effective_config.zarr_config.compressor.value} compression"
            )

        self.filemanager = FileManager(self.registry)
        self._initialize_runtime_services(progress_callback)

    @classmethod
    def from_compiled_execution(
        cls,
        execution_bundle: CompiledExecutionBundle,
        *,
        dataset_root: Union[str, Path],
        pipeline_config: PipelineConfig,
        selected_pipeline_path: Union[str, Path, None] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        transport_config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ) -> PipelineOrchestrator:
        """Create fresh runtime services around an admitted compiled domain."""
        contexts = tuple(execution_bundle.runtime_contexts.values())
        if not contexts:
            raise ValueError("Compile artifact missing compiled_contexts")
        source = contexts[0]
        source_filemanager = source.require_filemanager()
        orchestrator = cls.__new__(cls)
        orchestrator._initialize_runtime_identity(
            dataset_root,
            source.workspace_path,
            pipeline_config=pipeline_config,
            selected_pipeline_path=selected_pipeline_path,
            transport_config=transport_config,
        )
        orchestrator.registry = source_filemanager.registry
        orchestrator._initialize_runtime_services(progress_callback)
        return orchestrator.adopt_compiled_execution(execution_bundle)

    def _initialize_runtime_identity(
        self,
        dataset_root: Union[str, Path],
        workspace_path: Optional[Union[str, Path]],
        *,
        pipeline_config: Optional["PipelineConfig"],
        selected_pipeline_path: Union[str, Path, None],
        transport_config: CheckoutZMQConfig,
    ) -> None:
        self._executor_resources = None
        self._execution_cancellation = ExecutionCancellationAuthority()
        self.execution_id = f"local::{dataset_root}"
        self.transport_config = transport_config.resolved()
        self._pipeline_config: Optional[PipelineConfig] = (
            PipelineConfig() if pipeline_config is None else pipeline_config
        )

        resolved_dataset_root: Optional[Path] = None
        if dataset_root:
            resolved_dataset_root = Path(dataset_root)
            if not resolved_dataset_root.is_absolute():
                raise ValueError(
                    f"Dataset root must be absolute: {resolved_dataset_root}"
                )

        self._dataset_root_frozen = False

        self._dataset_root: Optional[Path] = resolved_dataset_root
        self.workspace_path = workspace_path
        self.source_dataset_root = resolved_dataset_root
        self.input_workspace_preparation_result: (
            InputWorkspacePreparationResult | None
        ) = None
        self.selected_pipeline_path = (
            Path(selected_pipeline_path) if selected_pipeline_path is not None else None
        )

        if self.dataset_root is None and self.workspace_path is None:
            raise ValueError(
                "Either dataset_root or workspace_path must be provided for PipelineOrchestrator."
            )

        self._dataset_root_frozen = True
        logger.info(f"DATASET_ROOT FROZEN: {self.dataset_root} is now immutable")

    def _initialize_runtime_services(
        self, progress_callback: Optional[Callable[[Dict[str, Any]], None]]
    ) -> None:
        self.input_dir: Optional[Path] = None
        self.source_handler: Optional[DatasetSource] = None
        self._source_handler_rebuild_type: type[DatasetSource] | None = None
        self.default_pipeline_definition: Optional[List[AbstractStep]] = None
        self._initialized: bool = False
        self._state: type[OrchestratorState] = OrchestratorCreated

        self.progress_callback = progress_callback
        if progress_callback:
            logger.info("PipelineOrchestrator initialized with progress callback")

        self._component_keys_cache: Dict[type[Axis], List[str]] = {}
        self.metadata_cache = MetadataCache()
        self._visualizers = {}

    def initialize_source_handler(
        self, resolved_config: GlobalPipelineConfig | None = None
    ) -> DatasetSource:
        """Initializes the dataset source handler."""
        if self.source_handler is not None:
            logger.debug("Dataset source handler already initialized.")
            return self.source_handler

        dataset_root = self.require_dataset_root()
        logger.info(
            f"Initializing dataset source handler using input directory: {self.input_dir}..."
        )
        try:
            shared_context = (
                self.get_effective_config()
                if resolved_config is None
                else resolved_config
            )
            source_bindings_config = shared_context.require_section(SourceBindingsConfig)
            if self._source_handler_rebuild_type is None:
                source_handler = shared_context.dataset_source.open(
                    dataset_root,
                    filemanager=self.filemanager,
                    source_bindings_config=source_bindings_config,
                )
            else:
                source_handler = self._source_handler_rebuild_type.create(
                    filemanager=self.filemanager,
                    source_bindings_config=source_bindings_config,
                )
                source_handler.dataset_root = Path(dataset_root)
                self._source_handler_rebuild_type = None
            self.source_handler = source_handler
            logger.info(
                f"Initialized source handler: {type(source_handler).__name__}"
            )
            return source_handler
        except Exception as e:
            error_msg = f"Failed to create dataset source handler: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

    def bind_input_workspace(
        self,
        result: InputWorkspacePreparationResult,
    ) -> None:
        """Bind a caller-prepared generic input workspace before initialization."""

        if self._initialized or self.state is not OrchestratorCreated:
            raise RuntimeError(
                "An input workspace can only be bound before initialization."
            )
        self.input_workspace_preparation_result = result
        self.source_dataset_root = Path(result.original_source_root)
        if Path(result.execution_dataset_root) == Path(self.require_dataset_root()):
            return
        self._rebind_dataset_root_for_prepared_workspace(result.execution_dataset_root)

    def source_binding_context(self, logical_dataset_id: str) -> SourceBindingContext:
        """Project the current source declaration and workspace owned by this dataset."""

        if not logical_dataset_id:
            raise ValueError("Source-binding context requires a logical dataset id.")
        if self.source_dataset_root is None or self.dataset_root is None:
            raise RuntimeError("Source-binding context requires a bound dataset root.")
        if self.pipeline_config is None:
            raise RuntimeError("Source-binding context requires a PipelineConfig.")
        return SourceBindingContext(
            logical_dataset_id=logical_dataset_id,
            display_dataset_root=self.source_dataset_root,
            execution_dataset_root=self.dataset_root,
            source_bindings=source_bindings_defaults_to_base(
                self.pipeline_config.source_bindings_config
            ),
            filemanager=self.filemanager,
            source_backend=Backend.DISK.value,
        )

    def _rebind_dataset_root_for_prepared_workspace(
        self,
        execution_dataset_root: Path,
    ) -> None:
        """Bind CREATED orchestrator execution to its prepared input workspace."""

        if self._initialized or self.state is not OrchestratorCreated:
            raise RuntimeError(
                "Prepared input workspace can only rebind a CREATED orchestrator."
            )
        self._rebind_created_dataset_root(Path(execution_dataset_root))
        self.execution_id = f"local::{self.dataset_root}"
        logger.info(
            "Prepared input workspace rebound orchestrator execution path to %s",
            self.dataset_root,
        )

    def _rebind_created_dataset_root(self, execution_dataset_root: Path) -> None:
        self._dataset_root_frozen = False
        try:
            self.dataset_root = execution_dataset_root
        finally:
            self._dataset_root_frozen = True

    def initialize(
        self,
        workspace_path: Optional[Union[str, Path]] = None,
        *,
        resolved_config: GlobalPipelineConfig | None = None,
    ) -> PipelineOrchestrator:
        """
        Initializes all required components for the orchestrator.
        Must be called before other processing methods.
        Returns self for chaining.
        """
        if self._initialized:
            logger.info("Orchestrator already initialized.")
            return self

        try:
            dataset_root = self.require_dataset_root()
            effective_config = (
                self.get_effective_config()
                if resolved_config is None
                else resolved_config
            )
            source_handler = self.initialize_source_handler(effective_config)
            source_handler.source_selection_role().require_available_source(
                dataset_root
            )

            logger.info("Initializing workspace with dataset source handler...")
            actual_input_dir = source_handler.initialize_workspace(
                dataset_root, self.filemanager
            )

            self.input_dir = Path(actual_input_dir)
            logger.info(f"Set input directory to: {self.input_dir}")

            try:
                vfs_cfg = effective_config.vfs_config
                logger.info(
                    "VFS config at init: read_backend=%s intermediate_backend=%s materialization_backend=%s",
                    vfs_cfg.read_backend,
                    vfs_cfg.intermediate_backend,
                    vfs_cfg.materialization_backend,
                )
            except Exception:
                logger.debug("Could not log VFS config at init", exc_info=True)

            if actual_input_dir != dataset_root:
                self.workspace_path = (
                    Path(actual_input_dir).parent
                    if Path(actual_input_dir).name != "workspace"
                    else Path(actual_input_dir)
                )
            else:
                self.workspace_path = None

            self._initialized = True
            self._state = OrchestratorReady

            logger.info("Caching component keys and metadata...")
            self.cache_component_keys()
            self.metadata_cache.cache_metadata(
                source_handler, dataset_root, self._component_keys_cache
            )

            self._ensure_workspace_metadata(effective_config)

            logger.info(
                "PipelineOrchestrator fully initialized with cached component keys and metadata."
            )
            return self
        except Exception as e:
            self._state = OrchestratorInitFailed
            logger.error(f"Failed to initialize orchestrator: {e}")
            raise

    def adopt_compiled_execution(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> PipelineOrchestrator:
        """Bind an admitted compiled source domain to this fresh runtime owner."""
        if self._initialized or self.state is not OrchestratorCreated:
            raise RuntimeError(
                "Compiled execution can only be adopted before initialization."
            )
        contexts = tuple(execution_bundle.runtime_contexts.values())
        if not contexts:
            raise ValueError("Compile artifact missing compiled_contexts")
        source = contexts[0]
        source_registry = source.require_admitted_source_workspace()
        for context in contexts:
            self._validate_context_matches_source(context, source, source_registry)
        if source_registry.get(Backend.MEMORY.value) is not self.registry.get(
            Backend.MEMORY.value
        ):
            raise ValueError(
                "Compiled execution memory backend does not match this runtime."
            )
        dataset_root = self.require_dataset_root()
        source_handler = source.require_source_handler()
        source_handler.source_selection_role().require_available_source(
            dataset_root
        )
        self.registry = dict(source_registry)
        self.filemanager = FileManager(self.registry)
        self.source_handler = source_handler
        self.input_dir = source.input_dir
        self.workspace_path = source.workspace_path
        self.default_pipeline_definition = list(execution_bundle.pipeline_definition)

        self._component_keys_cache[AxisFamily.active().partition_axis()] = list(
            execution_bundle.axis_ids
        )
        self._initialized = True
        self._state = OrchestratorReady
        return self

    def _validate_context_matches_source(
        self,
        context: CompiledContext,
        source: CompiledContext,
        source_registry: Mapping,
    ) -> None:
        if not context.matches_source_workspace(
            dataset_root=self.dataset_root,
            source=source,
            source_registry=source_registry,
        ):
            raise ValueError(
                "Compiled execution source domain does not match this runtime."
            )

    def compile_pipelines(
        self,
        pipeline_definition: Sequence[AbstractStep],
        partition_values: Optional[List[str]] = None,
        enable_visualizer_override: bool = False,
        is_zmq_execution: bool = False,
        debug_execution_policy: DebugExecutionPolicy = NoOpDebugExecutionPolicy(),
        *,
        resolved_config: GlobalPipelineConfig | None = None,
    ) -> CompiledExecutionBundle:
        """Compile the selected axes into one typed execution bundle."""
        return PipelineCompilationCoordinator(self).compile_pipelines(
            pipeline_definition=list(pipeline_definition),
            axis_filter=partition_values,
            enable_visualizer_override=enable_visualizer_override,
            is_zmq_execution=is_zmq_execution,
            debug_execution_policy=debug_execution_policy,
            resolved_config=resolved_config,
        )

    def cancel_execution(self) -> int:
        """Cancel ongoing execution by shutting down the executor."""
        self._execution_cancellation.request()

        if self._executor_resources is not None:
            return self._executor_resources.cancel_execution()
        return 0

    def run_in_process(
        self,
        steps: List[AbstractStep],
        *,
        resolved_config: GlobalPipelineConfig,
    ) -> Dict[str, ExecutionResult]:
        """Compile ``steps`` and execute them over this dataset in this process."""
        progress_queue = LoggedProgressQueue()
        set_progress_queue(progress_queue)
        bundle = self.compile_pipelines(steps, resolved_config=resolved_config)
        return self.execute_compiled_bundle(
            bundle,
            progress_queue=progress_queue,
            progress_context=self.progress_context(),
            max_workers=resolved_config.num_workers,
        )

    def execute_compiled_bundle(
        self,
        execution_bundle: CompiledExecutionBundle,
        *,
        progress_queue: ProgressQueue,
        progress_context: ProgressExecutionContext,
        max_workers: Optional[int] = None,
        visualizer: ExecutionVisualizerABC | None = None,
        log_file_base: Optional[str] = None,
        runtime_observation_mode: type[RuntimeObservationMode] | None = None,
        debug_execution_policy: DebugExecutionPolicy = NoOpDebugExecutionPolicy(),
        prepared_worker_runner: PreparedForkWorkerLaneRunner | None = None,
    ) -> Dict[str, ExecutionResult]:
        """Run the compiled bundle's contexts through the worker lanes."""

        return execute_bundle_request(
            self,
            project_dataclass(
                BundleExecutionRequest,
                progress_context,
                execution_bundle=execution_bundle,
                max_workers=max_workers,
                visualizer=visualizer,
                log_file_base=log_file_base,
                progress_queue=progress_queue,
                runtime_observation_mode=(
                    RuntimeObservationMode.for_compiled_bundle(execution_bundle)
                    if runtime_observation_mode is None
                    else runtime_observation_mode
                ),
                debug_execution_policy=debug_execution_policy,
                prepared_worker_runner=prepared_worker_runner,
            ),
        )

    @property
    def pipeline_config(self) -> Optional["PipelineConfig"]:
        """Get current pipeline configuration."""
        return self._pipeline_config

    @pipeline_config.setter
    def pipeline_config(self, value: PipelineConfig) -> None:
        """Replace the declaration through source invalidation once bound to a dataset."""
        if self.dataset_root is None:
            self._pipeline_config = value
        else:
            self.apply_pipeline_config(value)

    def apply_pipeline_config(self, pipeline_config: PipelineConfig) -> None:
        """Replace the declaration and invalidate changed source bindings."""
        if not isinstance(pipeline_config, PipelineConfig):
            raise TypeError(f"Expected PipelineConfig, got {type(pipeline_config)}")

        previous_config = self._pipeline_config
        previous_source_bindings = None
        if previous_config is not None:
            previous_resolved, _ = ObjectState.resolve_saved_object(
                previous_config,
                ancestor_objects_with_scopes=(
                    ObjectStateRegistry.get_ancestor_objects_with_scopes(
                        None, use_saved=True
                    )
                ),
            )
            previous_source_bindings = previous_resolved.source_bindings_config
        current_resolved, _ = ObjectState.resolve_saved_object(
            pipeline_config,
            ancestor_objects_with_scopes=(
                ObjectStateRegistry.get_ancestor_objects_with_scopes(
                    None, use_saved=True
                )
            ),
        )
        current_source_bindings = current_resolved.source_bindings_config
        source_bindings_changed = (
            previous_source_bindings is not None
            and previous_source_bindings != current_source_bindings
        )
        self._pipeline_config = pipeline_config

        if source_bindings_changed:
            self._invalidate_source_projection()

        logger.info(f"Applied orchestrator config for dataset: {self.dataset_root}")

    def _invalidate_source_projection(self) -> None:
        """Require normal initialization to rebuild source-owned dataset state."""

        if (
            self.source_handler is not None
            and type(self.source_handler).projects_declared_source_bindings()
        ):
            self._source_handler_rebuild_type = type(self.source_handler)
        self.source_handler = None
        self.input_dir = None
        self._initialized = False
        self._state = OrchestratorCreated
        self._component_keys_cache.clear()
        self.metadata_cache.clear_cache()

    def get_effective_config(
        self, *, for_serialization: bool = False
    ) -> GlobalPipelineConfig:
        """Get effective configuration for this orchestrator."""
        if self.pipeline_config is None:
            raise RuntimeError("No pipeline configuration available for resolution")

        result, _ = ObjectState.resolve_saved_object(
            self.pipeline_config,
            ancestor_objects_with_scopes=(
                ObjectStateRegistry.get_ancestor_objects_with_scopes(
                    None, use_saved=True
                )
            ),
        )
        if not isinstance(result, GlobalPipelineConfig):
            raise TypeError(
                "Resolved pipeline configuration must be GlobalPipelineConfig, "
                f"got {type(result).__name__}."
            )
        return result

    @classmethod
    def registered_at(cls, scope_id: str) -> PipelineOrchestrator | None:
        """Return the registered PipelineOrchestrator for ``scope_id``, if any."""
        candidate = ObjectStateRegistry.get_object(scope_id)
        return candidate if isinstance(candidate, cls) else None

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
