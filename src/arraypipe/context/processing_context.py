"""Processing contexts for ArrayPipe, one class per phase.

``ProcessingContext`` holds what the compiler decides for one multiprocessing-axis
value. ``CompilingContext`` is that state while the compiler fills it in;
``CompilingContext.freeze`` returns an immutable ``CompiledContext``, which is
what bundles and workers carry. ``CompiledContext.executing`` starts one
execution: an ``ExecutingContext`` holds the compiled facts plus the runtime
stores, caches and debug sink of that execution only.
"""
from __future__ import annotations

from arraypipe.config.zmq_config import CheckoutZMQConfig


from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Self, ClassVar, Any, TypeVar, cast


from arraypipe.artifact_store.runtime_stores import RuntimeValueStore
from arraypipe.axes.axis_declarations import Axis
from arraypipe.config.pipeline_config import TiffConfig
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.context.step_execution_observation import StepExecutionObservation
from arraypipe.context.runtime_values import (
    ClosedExecutionValues,
    ExecutionScopedValue,
    ExecutionValueScope,
    PendingExecutionValues,
    StepRuntimeValues,
)
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.debug.debug_event_sinks import NO_OP_DEBUG_EVENT_SINK
from arraypipe.debug.debug_runtime import (
    DebugEventSink,
    DebugExecutionContext,
)
from arraypipe.execution.runtime_pattern_cache import RuntimePatternDiscoveryCache
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentityPolicy
from arraypipe.steps.function_output_identity import FunctionOutputIdentityCache
from polystore.filemanager import FileManager

from arraypipe.application import ACTIVE_APPLICATION_ZMQ_CONFIG

_RuntimeStepValue = TypeVar("_RuntimeStepValue")
_RuntimeExecutionValue = TypeVar("_RuntimeExecutionValue", bound=ExecutionScopedValue)


@dataclass(frozen=True)
class RequiredVisualizer:
    """Streaming visualizer required by a compiled processing context."""

    backend_name: str | None
    config: StreamingConfig

    @property
    def key(self) -> tuple[type[ViewerFamily], int]:
        return (self.config.viewer_family, self.config.port)

    @property
    def launch_message(self) -> str:
        return (
            f"Launching {self.config.viewer_family.display_name} viewer "
            f"on port {self.config.port}"
        )


class ProcessingContext:
    """What the compiler decides for one multiprocessing-axis value.

    Attributes:
        step_plans: Compiled plan of each step, by step index.
        axis_id: The multiprocessing-axis value being processed.
        filemanager: FileManager for VFS operations.
        post_execute_hooks: Domain hooks bound for this compilation.
        output_dataset_root: Planned runtime output dataset root.
        pipeline_sequential_mode: Whether sequential combinations are pipeline-wide.
        pipeline_sequential_combinations: Combinations for pipeline-wide mode.
        current_sequential_combination: The combination this context compiles.
    """

    step_plans: dict[int, CompiledStepPlan]
    axis_id: str | None
    filemanager: FileManager | None
    source_handler: DatasetSource | None
    source_image_set_identity_policy: SourceImageSetIdentityPolicy
    input_dir: Path | None
    workspace_path: Path | None
    metadata_cache: dict[type[Axis], dict[str, str | None]] | None
    dataset_root: Path | None
    output_dataset_root: str | None

    @classmethod
    def require_parameter_name(cls) -> str:
        """Return the callable ABI name for runtime context injection."""
        return "context"

    def require_input_dir(self) -> Path:
        """Return the compiled input directory path or fail loud if unset."""
        if self.input_dir is None:
            raise RuntimeError(f"{type(self).__name__} requires input_dir.")
        return Path(self.input_dir)

    def require_axis_id(self) -> str:
        """Return the compiled multiprocessing-axis identity."""

        if not self.axis_id:
            raise ValueError(f"{type(self).__name__} requires an axis_id.")
        return self.axis_id

    def require_filemanager(self) -> FileManager:
        """Return the context's FileManager or fail loud if unbound."""
        if self.filemanager is None:
            raise ValueError(f"{type(self).__name__} has no file manager bound.")
        return self.filemanager

    def require_source_handler(self) -> DatasetSource:
        """Return the context's DatasetSource or fail loud if unbound."""
        if not self.source_handler:
            raise RuntimeError("DatasetSource not available in context.")
        return self.source_handler

    def require_metadata_cache(self) -> dict[type[Axis], dict[str, str | None]]:
        """Return the populated metadata cache, failing loud if unset."""
        if self.metadata_cache is None:
            raise RuntimeError(
                "ExecutingContext metadata_cache must be populated by create_context()"
            )
        return self.metadata_cache

    def require_step_plans(self) -> dict[int, Any]:
        """Return the compiled step plans, failing loud if unset."""
        if self.step_plans is None:
            raise ValueError("CompilationSession requires context.step_plans.")
        return self.step_plans

    def require_dataset_root(self) -> Path:
        """Return the compiled dataset root, failing loud if unset."""
        if self.dataset_root is None:
            raise ValueError("ExecutingContext requires dataset_root.")
        return Path(self.dataset_root)

    def matches_workspace_owner(
        self,
        *,
        dataset_root: Path,
        metadata_handler: object,
        filemanager: object,
    ) -> bool:
        """Return whether this context is still bound to the given workspace owners."""
        if self.dataset_root is None or self.source_handler is None:
            return False
        return (
            dataset_root == Path(self.dataset_root)
            and metadata_handler is self.source_handler.metadata_handler
            and filemanager is self.filemanager
        )

    def require_output_dataset_root(self) -> Path:
        """Return the compiled output dataset root path, failing loud if unset."""
        if self.output_dataset_root is None:
            raise ValueError(
                "Analysis consolidation requires the compiled output plate root."
            )
        return Path(self.output_dataset_root)


class CompilingContext(ProcessingContext):
    """A processing context while the compiler fills it in.

    OWNERSHIP: only ``PipelineOrchestrator.create_context`` builds one.
    """

    def __init__(
        self,
        step_plans: dict[int, CompiledStepPlan] | None = None,
        axis_id: str | None = None,
        filemanager: FileManager | None = None,
        tiff_config: TiffConfig | None = None,
        post_execute_hooks: tuple[PostExecuteHook, ...] = (),
        output_dataset_root: str | None = None,
        transport_config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ):
        self.step_plans = {} if step_plans is None else dict(step_plans)
        self.source_image_set_identity_policy = SourceImageSetIdentityPolicy()
        self.axis_id = axis_id
        self.filemanager = filemanager
        self.source_handler = None
        self.input_dir: Path | None = None
        self.workspace_path: Path | None = None
        self.dataset_root: Path | None = None
        self.required_visualizers: list[RequiredVisualizer] = []
        self.step_axis_filters: StepAxisFilterMap = {}
        self.metadata_cache: dict[type[Axis], dict[str, str | None]] | None = None
        self.tiff_config = tiff_config if tiff_config is not None else TiffConfig()
        self.post_execute_hooks = tuple(post_execute_hooks)
        self.output_dataset_root = output_dataset_root
        self.transport_config = transport_config.resolved()
        self.pipeline_sequential_mode = False
        self.pipeline_sequential_combinations: Sequence[tuple[object, ...]] | None = None
        self.current_sequential_combination: tuple[object, ...] | None = None

    def freeze(self) -> CompiledContext:
        """Return the immutable compiled context once every fact is set."""

        if not self.axis_id:
            raise RuntimeError("Cannot freeze ProcessingContext: 'axis_id' is not set.")
        if self.filemanager is None:
            raise RuntimeError(
                "Cannot freeze ProcessingContext: 'filemanager' is not set."
            )
        return CompiledContext(vars(self))

    def for_context_from_context(self, owner):
        """Handle context presence for CompilationDatasetScope.from_context."""
        if self.dataset_root is None:
            raise ValueError('Compilation dataset scope requires context.dataset_root.')
        return owner(Path(self.dataset_root))


class CompiledContext(ProcessingContext):
    """The compiler's immutable result for one axis value (or combination)."""

    filemanager: FileManager

    def __init__(self, compiled_facts: dict[str, object]):
        object.__setattr__(self, "_compiled_facts", frozenset(compiled_facts))
        self.__dict__.update(compiled_facts)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot set {name!r}."
        )

    def compiled_facts(self) -> dict[str, object]:
        return {name: self.__dict__[name] for name in self._compiled_facts}

    def with_step_plans(
        self, step_plans: dict[int, CompiledStepPlan]
    ) -> CompiledContext:
        """Return this compiled context with its step plans replaced."""
        return CompiledContext(self.compiled_facts() | {"step_plans": step_plans})

    def require_admitted_source_workspace(self):
        """Verify the source handler, input_dir and filemanager are admitted; return the backend registry."""
        if (
            self.source_handler is None
            or self.input_dir is None
            or self.filemanager is None
        ):
            raise ValueError("Compiled execution lacks its admitted source workspace.")
        return self.filemanager.registry

    def matches_source_workspace(
        self,
        *,
        dataset_root,
        source: CompiledContext,
        source_registry: Mapping,
    ) -> bool:
        """Whether this context shares the same admitted source domain and backend registry."""
        return not (
            self.dataset_root != dataset_root
            or self.input_dir != source.input_dir
            or self.workspace_path != source.workspace_path
            or self.source_handler is not source.source_handler
            or self.filemanager is None
            or self.filemanager.registry.keys() != source_registry.keys()
            or any(
                backend is not source_registry[name]
                for name, backend in self.filemanager.registry.items()
            )
        )

    def executing(
        self,
        execution_runtime: WorkerLaneExecutionContext | None = None,
    ) -> ExecutingContext:
        """Start one execution of this compiled context."""
        return ExecutingContext(self, execution_runtime)


class RuntimeDomainCache:
    """Base for domain-owned runtime caches attached lazily to ExecutingContext."""

    @classmethod
    def create_for_context(cls, context: ExecutingContext) -> Self:
        """Construct a fresh cache instance for ``context``."""
        del context
        return cls()

    @classmethod
    def for_context(cls, context: ExecutingContext) -> Self:
        """Return the context-scoped instance of this cache."""
        return context.get_runtime_cache(cls, cls.create_for_context)

    def clear(self) -> None:
        """Release cached runtime state."""

    def is_bound_to_context(self, context: ExecutingContext) -> bool:
        """Return whether this cache instance remains valid for ``context``."""
        del context
        return True


RuntimeDomainCacheT = TypeVar("RuntimeDomainCacheT", bound=RuntimeDomainCache)


class ExecutingContext(CompiledContext, DebugExecutionContext):
    """One execution of a compiled context, with that execution's state.

    ``execution_runtime`` is the worker lane running it; dataset-scoped steps
    run in the parent without a lane.
    """

    _runtime_execution_values: ExecutionValueScope

    def runtime_execution_value(
        self,
        value_type: type[_RuntimeExecutionValue],
        *,
        factory: Callable[[], _RuntimeExecutionValue] | None = None,
    ) -> _RuntimeExecutionValue:
        """Resolve live state once for this entered executing context.

        It survives step cleanup and is closed before the context's execution ends.
        The value is never serialized with compiled facts or completion arguments.
        """
        return cast(
            _RuntimeExecutionValue,
            self._runtime_execution_values.value(value_type, factory=factory),
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self._runtime_execution_values.close(exc_type, exc, traceback)
        finally:
            self._runtime_execution_values = ClosedExecutionValues()

    def __enter__(self) -> ExecutingContext:
        self._runtime_execution_values = self._runtime_execution_values.enter()
        return self

    def __init__(
        self,
        compiled: CompiledContext,
        execution_runtime: WorkerLaneExecutionContext | None = None,
    ):

        CompiledContext.__init__(self, compiled.compiled_facts())
        self.runtime_value_store = RuntimeValueStore()
        self._runtime_domain_caches: dict[type[RuntimeDomainCache], RuntimeDomainCache] = {}
        self.runtime_function_output_identity_cache = FunctionOutputIdentityCache()
        self.runtime_pattern_discovery_cache = RuntimePatternDiscoveryCache()
        self.completed_step_outputs = StepExecutionObservation.empty()
        self.debug_event_sink = NO_OP_DEBUG_EVENT_SINK
        self.execution_runtime = execution_runtime
        self._runtime_step_values: StepRuntimeValues | None = None
        self._runtime_execution_values = PendingExecutionValues()
        if execution_runtime is not None:
            execution_runtime.install_debug_sink(self)

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._compiled_facts:
            CompiledContext.__setattr__(self, name, value)
        object.__setattr__(self, name, value)

    def get_runtime_cache(
        self,
        cache_type: type[RuntimeDomainCacheT],
        factory: Callable[[ExecutingContext], RuntimeDomainCacheT],
    ) -> RuntimeDomainCacheT:
        """Return a context-scoped domain cache, creating or refreshing it lazily."""
        cached = self._runtime_domain_caches.get(cache_type)
        if cached is None or not cached.is_bound_to_context(self):
            cached = factory(self)
            self._runtime_domain_caches[cache_type] = cached
        if not isinstance(cached, cache_type):
            raise TypeError(
                f"Expected runtime cache {cache_type.__name__}, got {type(cached).__name__}."
            )
        return cached

    def clear_runtime_caches(self) -> None:
        """Release all attached domain runtime caches."""
        for cache in self._runtime_domain_caches.values():
            cache.clear()

    def require_execution_runtime(self):
        """Return this context's execution runtime or fail loud if unbound."""
        if self.execution_runtime is None:
            raise RuntimeError(
                "Streaming component domain requires ExecutingContext.execution_runtime "
                "for the multiprocessing axis."
            )
        return self.execution_runtime

    def execution_axis_count(self) -> int:
        """Return how many axis values this execution's lane runs; 0 without a lane."""
        if self.execution_runtime is None:
            return 0
        return len(self.execution_runtime.execution_axis_values)

    def record_completed_step_outputs(
        self, observation: StepExecutionObservation
    ) -> None:
        """Own completed persisted facts across step cleanup and worker transfer."""

        if observation is self.completed_step_outputs:
            return
        self.completed_step_outputs = StepExecutionObservation.combine(
            (self.completed_step_outputs, observation)
        )

    def release_execution_image_cache(self) -> None:
        """Release image reuse storage without discarding runtime observations."""
        self.clear_runtime_caches()

    @contextmanager
    def runtime_step_scope(self) -> Iterator[None]:
        """Own runtime-only values for exactly one FunctionStep invocation."""
        previous = self._runtime_step_values
        self._runtime_step_values = StepRuntimeValues()
        try:
            yield
        finally:
            self._runtime_step_values = previous

    def runtime_step_value(
        self,
        value_type: type[_RuntimeStepValue],
        *,
        factory: Callable[[], _RuntimeStepValue] | None = None,
    ) -> _RuntimeStepValue:
        """Resolve one declared runtime value shared within the active step."""
        values = self._runtime_step_values
        if values is None:
            raise RuntimeError("Runtime step values require an active FunctionStep.")
        return cast(_RuntimeStepValue, values.value(value_type, factory=factory))

    def record_runtime_step_outputs(
        self, observation: StepExecutionObservation
    ) -> None:
        """Retain exporter-owned output facts within the active step only."""

        values = self._runtime_step_values
        if values is None:
            raise RuntimeError(
                "Runtime output observations require an active FunctionStep."
            )
        values.replace(
            StepExecutionObservation,
            StepExecutionObservation.combine(
                (
                    self.runtime_step_value(
                        StepExecutionObservation,
                        factory=StepExecutionObservation.empty,
                    ),
                    observation,
                )
            ),
        )

    @property
    def runtime_step_outputs(self) -> StepExecutionObservation | None:
        """Return derived output facts admitted during the active step."""

        if self._runtime_step_values is None:
            return None
        return self.runtime_step_value(
            StepExecutionObservation,
            factory=StepExecutionObservation.empty,
        )

    def install_debug_event_sink(self, debug_event_sink: DebugEventSink) -> None:
        """Install the debug sink selected for this execution context."""

        if not isinstance(debug_event_sink, DebugEventSink):
            raise TypeError(
                "debug_event_sink must be DebugEventSink, "
                f"got {type(debug_event_sink).__name__}."
            )
        self.debug_event_sink = debug_event_sink

    def for_context_observe_export_paths(self, owner, StepExecutionObservation, paths: Sequence[str]) -> None:
        """Handle context presence for CellProfilerImageSetNumbering.observe_export_paths."""
        if self.runtime_step_outputs is None:
            return
        numbers: dict[str, list[int]] = {}
        for (axis_id, _source_identity), number in owner._numbers.items():
            numbers.setdefault(axis_id, []).append(number)
        by_axis = MappingProxyType({axis_id: tuple(values) for axis_id, values in numbers.items()})
        self.record_runtime_step_outputs(StepExecutionObservation(MappingProxyType({}), sample_numbers_by_export_path=MappingProxyType({Path(path): by_axis for path in paths})))

    _virtual_source_path_resolver: ClassVar[
        Callable[[ExecutingContext, str | Path, FileManager], Path | None] | None
    ] = None

    @classmethod
    def register_virtual_source_path_resolver(
        cls,
        resolver: Callable[[ExecutingContext, str | Path, FileManager], Path | None],
    ) -> None:
        """Register the domain resolver for virtual workspace source paths."""
        cls._virtual_source_path_resolver = resolver

    def resolve_virtual_source_path(self, source_path: str | Path) -> Path:
        """Resolve one virtual workspace path to its physical source path."""
        if self.filemanager is None:
            raise RuntimeError("Virtual workspace source resolution requires a runtime FileManager.")
        resolver = type(self)._virtual_source_path_resolver
        if resolver is not None:
            resolved = resolver(self, source_path, self.filemanager)
            if resolved is not None:
                return resolved
        return Path(source_path).resolve(strict=False)
