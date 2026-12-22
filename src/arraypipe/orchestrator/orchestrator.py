"""Consolidated orchestrator module for ArrayPipe.

This module provides a unified PipelineOrchestrator class that implements
a two-phase (compile-all-then-execute-all) pipeline execution model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from arraypipe.orchestrator.compilation_coordinator import (
    AxisCompilationRequest,
    CompilationOrchestratorPort,
    InitializedOrchestratorInputs,
    _available_partition_values,
    _compiler_pipeline_scope_id,
    _compiler_step_scope_id,
    _empty_compiled_bundle,
    _refresh_function_objects_in_steps,
    _resolve_step_axis_filters,
    strip_step_attributes,
)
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
from arraypipe.runtime.viewer.viewer_lifecycle import ManagedViewerLifecycleMixin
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
from arraypipe.progress.types import (
    LoggedProgressQueue,
    ProgressExecutionContext,
    ProgressQueue,
    progress_queue_scope,
)
from arraypipe.source.source_binding_context import SourceBindingContext
from arraypipe.steps.abstract import AbstractStep
from arraypipe.util.metadata_cache import MetadataCache
from arraypipe.axes.alias_property import AliasProperty
from arraypipe.context.processing_context import CompilingContext
from arraypipe.axes.axis_declarations import GroupingDeclaration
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
from arraypipe.array_pipeline.compilation_session import CompilationDatasetScope
from arraypipe.config.pipeline_config import CompilationDebugConfig
from arraypipe.array_pipeline.compilation_session import CompilationPathResolver
from arraypipe.array_pipeline.compilation_session import CompilationSession
from arraypipe.progress.types import CompileProgressPhase
from arraypipe.array_pipeline.compiled_execution import CompiledRuntimeEnvironmentPlan
from arraypipe.source.workspace_source_projection_entries import DEFAULT_SOURCE_PROJECTION_CACHE
from arraypipe.pipeline.materialization_flag_planner import MaterializationFlagPlanner
from arraypipe.execution.orchestrator_states import OrchestratorCompileFailed
from arraypipe.execution.orchestrator_states import OrchestratorCompiled
from arraypipe.config.streaming_config_base import PartitionFilterConfig
from arraypipe.pipeline.compile_validators import PipelineCompileValidator
from arraypipe.array_pipeline.compiler import PipelineCompiler
from arraypipe.array_pipeline.resolved_pipeline_definition import ResolvedPipelineDefinition
from arraypipe.progress.types import RunningProgressStatus
from arraypipe.axes.axis_filter import StepAxisFilterMap
from arraypipe.config.pipeline_config import VFSConfig
import dill as pickle
from dataclasses import replace
from arraypipe.array_pipeline.compilation_session import resolve_declared_dataclass_paths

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

    def require_pipeline_config(self) -> PipelineConfig:
        """Return the bound pipeline config or fail loud if absent."""
        if self.pipeline_config is None:
            raise RuntimeError("Missing pipeline config; cannot resolve pipeline.")
        return self.pipeline_config

    def _require_uninitialized_created(self, message: str) -> None:
        if self._initialized:
            raise RuntimeError(message)
        self.state.require_created(message)

    def bind_input_workspace(
        self,
        result: InputWorkspacePreparationResult,
    ) -> None:
        """Bind a caller-prepared generic input workspace before initialization."""

        self._require_uninitialized_created(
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

        self._require_uninitialized_created(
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
        self._require_uninitialized_created(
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
        return pipeline_compilation_coordinator_compile_pipelines(self, 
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
        with progress_queue_scope(LoggedProgressQueue()) as progress_queue:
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
        visualizer: ManagedViewerLifecycleMixin | None = None,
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

        if component_filter is not None:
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


def pipeline_compilation_coordinator_validate_backend_compatibility(vfs_config: VFSConfig, inputs: InitializedOrchestratorInputs) -> None:
    """Validate configured read backend against source handler support."""
    configured_read_backend = vfs_config.read_backend
    if configured_read_backend is None:
        return
    read_backend = configured_read_backend.backend
    if read_backend is Backend.AUTO:
        return
    available_backends = inputs.source_handler.available_backends(
        inputs.input_dir
    )
    if read_backend not in available_backends:
        raise ValueError(
            f"{inputs.source_handler.source_name} does not support read_backend={read_backend.value}. "
            f"Supported backends for this dataset: {[b.value for b in available_backends]}. "
            "Update vfs_config.read_backend (or set it to 'auto') and recompile."
        )


def _pipeline_compilation_coordinator_validate_compile_request(orchestrator: CompilationOrchestratorPort, pipeline_definition: Sequence[AbstractStep]) -> None:
    if not orchestrator.is_initialized():
        raise RuntimeError(
            "PipelineOrchestrator must be explicitly initialized before calling compile_pipelines()."
        )
    if pipeline_definition is None:
        raise ValueError(
            "A valid pipeline definition (List[AbstractStep]) must be provided."
        )


def _pipeline_compilation_coordinator_configured_partition_values(orchestrator: CompilationOrchestratorPort, effective_config: GlobalPipelineConfig) -> Optional[List[Union[str, int]]]:
    partition_filter_config = effective_config.require_section(
        PartitionFilterConfig
    )
    if not partition_filter_config.has_partition_filter:
        return None
    available_values = _available_partition_values(
        orchestrator, effective_config
    )
    resolved_values = partition_filter_config.resolve_values(available_values)
    logger.info(
        f"Partition filter: {partition_filter_config.partition_filter} "
        f"(mode={partition_filter_config.partition_filter_mode.name}) "
        f"→ {len(resolved_values)} partition values to process: {resolved_values}"
    )
    return list(resolved_values)


def _pipeline_compilation_coordinator_resolve_pipeline_once(orchestrator: CompilationOrchestratorPort, pipeline_definition: List[AbstractStep]) -> ResolvedPipelineDefinition:
    """Admit submitted saved declarations without registering editor states."""
    pipeline_config = orchestrator.require_pipeline_config()
    compiler_scope = _compiler_pipeline_scope_id(
        str(orchestrator.dataset_root), pipeline_definition
    )
    ancestors = (
        *ObjectStateRegistry.get_ancestor_objects_with_scopes(
            compiler_scope, use_saved=True
        ),
        (compiler_scope, pipeline_config),
    )
    resolved_steps = []
    step_scopes = {}
    step_provenance = {}
    for index, step in enumerate(pipeline_definition):
        scope = _compiler_step_scope_id(compiler_scope, step, index)
        resolved_step, provenance = ObjectState.resolve_saved_object(
            step, scope_id=scope, ancestor_objects_with_scopes=ancestors
        )
        resolved_steps.append(resolved_step)
        step_scopes[index] = scope
        step_provenance[index] = provenance
    pipeline_definition[:] = resolved_steps
    _refresh_function_objects_in_steps(pipeline_definition)
    enabled_indices = [
        index for index, step in enumerate(pipeline_definition) if step.enabled
    ]
    pipeline_definition[:] = [
        pipeline_definition[index] for index in enabled_indices
    ]
    return ResolvedPipelineDefinition(
        steps=pipeline_definition,
        step_scope_ids={
            index: step_scopes[original_index]
            for index, original_index in enumerate(enabled_indices)
        },
        step_provenance={
            index: step_provenance[original_index]
            for index, original_index in enumerate(enabled_indices)
        },
    )


def _pipeline_compilation_coordinator_resolve_global_step_axis_filters(orchestrator: CompilationOrchestratorPort, pipeline: ResolvedPipelineDefinition, global_config: GlobalPipelineConfig) -> StepAxisFilterMap:
    temp_context = orchestrator.create_context(
        "temp", resolved_config=global_config
    )
    _resolve_step_axis_filters(
        pipeline,
        temp_context,
        orchestrator,
        global_config,
    )
    return temp_context.step_axis_filters


def _pipeline_compilation_coordinator_emit_axis_compile_progress(orchestrator: CompilationOrchestratorPort, axis_id: str, completed: int, total: int) -> None:
    orchestrator.progress_context().emit(
        axis_id=axis_id,
        step_name="compilation",
        phase=CompileProgressPhase,
        status=RunningProgressStatus,
        completed=completed,
        total=total,
        percent=(completed / total) * 100.0,
    )


def _pipeline_compilation_coordinator_compile_axis_values(orchestrator: CompilationOrchestratorPort, request: AxisCompilationRequest, axis_values: Sequence[str]) -> Dict[str, CompiledContext]:
    request.pipeline.invocation_contract_provider
    compiled_contexts: Dict[str, CompiledContext] = {}
    responsible_axis_value = sorted(axis_values)[0]
    total_axis_values = len(axis_values)
    for completed, axis_id in enumerate(axis_values, start=1):
        compiled_contexts.update(
            _pipeline_compilation_coordinator_compile_axis_value(orchestrator, 
                request=request,
                axis_id=axis_id,
                metadata_writer=axis_id == responsible_axis_value,
            )
        )
        _pipeline_compilation_coordinator_emit_axis_compile_progress(orchestrator, 
            axis_id,
            completed,
            total_axis_values,
        )
    return compiled_contexts


def _pipeline_compilation_coordinator_open_axis_compiler(request: AxisCompilationRequest, axis_id: str, metadata_writer: bool, *, sequential_combinations: Sequence[tuple[object, ...]] | None = None, current_combination: tuple[object, ...] | None = None) -> tuple[CompilingContext, CompilationSession, PipelineCompiler]:
    context = request.context_for(axis_id)
    if sequential_combinations is not None:
        context.pipeline_sequential_mode = True
        context.pipeline_sequential_combinations = sequential_combinations
        context.current_sequential_combination = current_combination
    session = request.initialize_axis_session(context, metadata_writer)
    return context, session, PipelineCompiler(session)


def _pipeline_compilation_coordinator_compile_initialized_context(request: AxisCompilationRequest, compiler: PipelineCompiler) -> CompiledContext:
    return compiler.compile_single_axis_context(
        materialization_planner=request.materialization_planner,
        enable_visualizer_override=request.enable_visualizer_override,
    )


def _pipeline_compilation_coordinator_compile_axis_value(orchestrator: CompilationOrchestratorPort, *, request: AxisCompilationRequest, axis_id: str, metadata_writer: bool) -> Dict[str, CompiledContext]:
    context, session, compiler = _pipeline_compilation_coordinator_open_axis_compiler(
        request, axis_id, metadata_writer
    )
    compiler.validate_sequential_components_for_session()
    PipelineCompiler.analyze_pipeline_sequential_mode(
        context,
        session.global_config,
        orchestrator,
    )
    if (
        context.pipeline_sequential_mode
        and context.pipeline_sequential_combinations
    ):
        return _pipeline_compilation_coordinator_compile_sequential_axis_contexts(
            request=request,
            temp_context=context,
            axis_id=axis_id,
            metadata_writer=metadata_writer,
        )
    return {axis_id: _pipeline_compilation_coordinator_compile_initialized_context(request, compiler)}


def _pipeline_compilation_coordinator_compile_sequential_axis_contexts(*, request: AxisCompilationRequest, temp_context: CompilingContext, axis_id: str, metadata_writer: bool) -> Dict[str, CompiledContext]:
    compiled_contexts: Dict[str, CompiledContext] = {}
    combinations = temp_context.pipeline_sequential_combinations or ()
    for combo_idx, combo in enumerate(combinations):
        _, _, compiler = _pipeline_compilation_coordinator_open_axis_compiler(
            request,
            axis_id,
            metadata_writer,
            sequential_combinations=combinations,
            current_combination=combo,
        )
        compiled_contexts[f"{axis_id}__combo_{combo_idx}"] = (
            _pipeline_compilation_coordinator_compile_initialized_context(request, compiler)
        )
    return compiled_contexts


def _pipeline_compilation_coordinator_finalize_compilation(orchestrator: CompilationOrchestratorPort, pipeline_definition: List[AbstractStep], compiled_contexts: Mapping[str, CompiledContext], effective_config: GlobalPipelineConfig) -> None:
    _pipeline_compilation_coordinator_log_path_planning_summary(compiled_contexts)
    logger.info("Stripping attributes from pipeline definition steps.")
    strip_step_attributes(pipeline_definition, {})
    orchestrator._state = OrchestratorCompiled
    logger.info(
        f"Execution config: {effective_config.num_workers} workers configured for pipeline execution"
    )
    logger.info(
        f"Compilation complete: {len(compiled_contexts)} partition values compiled successfully"
    )
    logger.debug(
        "Pipeline definition stripped before compiler return: %s steps",
        len(pipeline_definition),
    )


def _pipeline_compilation_coordinator_log_path_planning_summary(compiled_contexts: Mapping[str, CompiledContext]) -> None:
    if not compiled_contexts:
        return
    first_context = next(iter(compiled_contexts.values()))
    logger.info("📁 PATH PLANNING SUMMARY:")
    logger.info("   Main pipeline output: %s", first_context.output_dataset_root)
    for step_id, plan in first_context.step_plans.items():
        plan.log_materialization_summary(step_id, logger)


def _pipeline_compilation_coordinator_calculate_worker_assignments(axis_ids: list[str], num_workers: int) -> dict[str, list[str]]:
    """Assign partition identities to stable worker slots."""
    if num_workers <= 0:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if len(set(axis_ids)) != len(axis_ids):
        raise ValueError(f"Duplicate axis IDs: {axis_ids}")

    slots: dict[str, list[str]] = {f"worker_{idx}": [] for idx in range(num_workers)}
    for idx, axis_id in enumerate(sorted(axis_ids)):
        slot = f"worker_{idx % num_workers}"
        slots[slot].append(axis_id)
    return {slot: owned for slot, owned in slots.items() if owned}


def _pipeline_compilation_coordinator_write_compilation_debug_bundle_if_configured(pipeline_config: GlobalPipelineConfig, execution_bundle: CompiledExecutionBundle) -> None:
    compilation_debug_config = pipeline_config.require_section(
        CompilationDebugConfig
    )
    if not compilation_debug_config.enabled:
        return
    dump_path = compilation_debug_config.compiled_execution_bundle_path
    if dump_path is None:
        logger.warning(
            "CompilationDebugConfig enabled but no "
            "compiled_execution_bundle_path was set."
        )
        return
    dump_path = Path(dump_path)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    transport_bundle = execution_bundle.for_transport_serialization()
    with dump_path.open("wb") as handle:
        pickle.dump(
            transport_bundle.transport_contexts,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def pipeline_compilation_coordinator_compile_pipelines(orchestrator: CompilationOrchestratorPort, pipeline_definition: List[AbstractStep], axis_filter: Optional[List[str]] = None, enable_visualizer_override: bool = False, is_zmq_execution: bool = False, debug_execution_policy: DebugExecutionPolicy = NoOpDebugExecutionPolicy(), *, resolved_config: GlobalPipelineConfig | None = None) -> CompiledExecutionBundle:
    """Compile-all phase: prepare execution artifacts for each axis value."""
    _pipeline_compilation_coordinator_validate_compile_request(orchestrator, pipeline_definition)
    try:
        effective_config = (
            orchestrator.get_effective_config()
            if resolved_config is None
            else resolved_config
        )
        configured_values = _pipeline_compilation_coordinator_configured_partition_values(orchestrator, effective_config)
        if configured_values is None:
            resolved_axis_filter: Optional[List[Union[str, int]]] = (
                list(axis_filter) if axis_filter is not None else None
            )
        elif axis_filter is not None:
            resolved_axis_filter = [
                value for value in configured_values if value in axis_filter
            ]
            logger.info(
                f"Intersected with axis_filter: {len(resolved_axis_filter)} partition values remain"
            )
        else:
            resolved_axis_filter = configured_values
        axis_values_to_process = orchestrator.get_component_keys(
            AxisFamily.active().partition_axis(),
            resolved_axis_filter,
            resolved_config=effective_config,
        )
        if not axis_values_to_process:
            logger.warning("No axis values found to process based on filter.")
            return _empty_compiled_bundle(
                pipeline_definition, effective_config, is_zmq_execution,
            )

        logger.info(
            f"Starting compilation for axis values: {', '.join(axis_values_to_process)}"
        )

        pipeline_inputs = _pipeline_compilation_coordinator_resolve_pipeline_once(orchestrator, pipeline_definition)
        if not pipeline_definition:
            logger.warning(
                "All steps were disabled. Pipeline is empty after filtering."
            )
            return _empty_compiled_bundle(
                pipeline_definition, effective_config, is_zmq_execution,
            )
        inputs = orchestrator.require_initialized_inputs()
        path_resolver = CompilationPathResolver(
            dataset_scope=CompilationDatasetScope.from_path(inputs.dataset_root),
            filemanager=orchestrator.filemanager,
            backend=Backend.DISK.value,
        )
        effective_config = resolve_declared_dataclass_paths(
            effective_config,
            path_resolver,
            owner="PipelineConfig",
        )
        num_workers = effective_config.num_workers
        num_workers = debug_execution_policy.compile_worker_count(num_workers)
        resolved_steps = tuple(
            resolve_declared_dataclass_paths(
                step,
                path_resolver,
                owner=f"pipeline step {index}",
            )
            for index, step in enumerate(pipeline_inputs.steps)
        )
        pipeline_inputs = replace(
            pipeline_inputs,
            steps=resolved_steps,
        )
        pipeline_compilation_coordinator_validate_backend_compatibility(effective_config.vfs_config, inputs)
        global_step_axis_filters = _pipeline_compilation_coordinator_resolve_global_step_axis_filters(orchestrator, 
            pipeline_inputs,
            effective_config,
        )
        compile_validators = PipelineCompileValidator.bind_all(effective_config)
        axis_request = AxisCompilationRequest(
            orchestrator=orchestrator,
            global_config=effective_config,
            pipeline=pipeline_inputs,
            path_resolver=path_resolver,
            global_step_axis_filters=global_step_axis_filters,
            materialization_planner=MaterializationFlagPlanner(
                pipeline_config=effective_config,
                source_handler=inputs.source_handler,
                filemanager=orchestrator.filemanager,
                input_dir=inputs.input_dir,
                available_axis_values=orchestrator.get_component_keys(
                    AxisFamily.active().partition_axis(),
                    resolved_config=effective_config,
                ),
            ),
            source_projections_by_axis=DEFAULT_SOURCE_PROJECTION_CACHE.partition_by_axes(
                orchestrator.source_workspace_projection(
                    resolved_config=effective_config
                ),
                axis_ids=axis_values_to_process,
            ),
            enable_visualizer_override=enable_visualizer_override,
            is_zmq_execution=is_zmq_execution,
            compile_validators=compile_validators,
        )
        pipeline_inputs.validate_source_group_domains(
            orchestrator, effective_config
        )
        PipelineCompileValidator.validate_all_pipelines(
            compile_validators,
            axis_request,
        )
        compiled_contexts = _pipeline_compilation_coordinator_compile_axis_values(orchestrator, 
            axis_request,
            axis_values_to_process,
        )
        worker_assignments = _pipeline_compilation_coordinator_calculate_worker_assignments(
            list(CompiledExecutionBundle.context_axis_ids(compiled_contexts)),
            num_workers,
        )
        runtime_environment = debug_execution_policy.compiled_runtime_environment(
            CompiledRuntimeEnvironmentPlan.from_global_config(
                effective_config,
                compiled_contexts=compiled_contexts,
                server_mode=is_zmq_execution,
            )
        )
        _pipeline_compilation_coordinator_finalize_compilation(orchestrator, 
            pipeline_definition,
            compiled_contexts,
            effective_config,
        )
        execution_bundle = CompiledExecutionBundle.from_runtime_contexts(
            pipeline_definition=pipeline_definition,
            runtime_contexts=compiled_contexts,
            worker_assignments=worker_assignments,
            runtime_environment=runtime_environment,
        )
        _pipeline_compilation_coordinator_write_compilation_debug_bundle_if_configured(
            effective_config,
            execution_bundle,
        )
        return execution_bundle
    except Exception as e:
        orchestrator._state = OrchestratorCompileFailed
        logger.error(f"Failed to compile pipelines: {e}")
        raise
