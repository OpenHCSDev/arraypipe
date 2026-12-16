"""The services an application's agent capabilities run against."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from arraypipe.agent.path_policy import AgentPathPolicy, AgentPathPolicyError
from arraypipe.agent.profile import AgentProfile
from arraypipe.agent.services.architecture_projection_service import (
    ArchitectureProjectionService,
)
from arraypipe.agent.services.artifact_plan_inspection_summary import (
    ArtifactPlanProjectionService,
)
from arraypipe.agent.services.authoring_context_service import (
    AgentAuthoringContextService,
)
from arraypipe.agent.services.config_service import ConfigService
from arraypipe.agent.services.dataset_inspection_service import DatasetInspectionService
from arraypipe.agent.services.dataset_streaming_service import DatasetStreamingService
from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.agent.services.endpoint_function_catalog_state import (
    EndpointFunctionCatalogServiceABC,
)
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
)
from arraypipe.agent.services.knowledge_base_service import KnowledgeBaseService
from arraypipe.agent.services.local_function_catalog_service import (
    LocalFunctionCatalogService,
)
from arraypipe.agent.services.object_state_field_help_service import (
    ObjectStateFieldHelpService,
)
from arraypipe.agent.services.runtime_server_service import RuntimeServerService
from arraypipe.agent.services.selected_dataset_service import SelectedDatasetService
from arraypipe.agent.services.ui_bridge_service import ApplicationUiBridgeService
from arraypipe.agent.services.viewer_endpoint_discovery import (
    ViewerEndpointDiscoveryService,
)
from arraypipe.agent.services.viewer_window_service import ViewerWindowService
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.dataset_sources.workspace_metadata_config import workspace_metadata_config
from arraypipe.session.session import Session
from arraypipe.session.session_policies import CallerThread, DatasetAccess, MainThread
from formbridge.bridge.service import UiBridgeService
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count
from arraypipe.agent.dto.common import SCHEMA_VERSION, RenderedSource
from arraypipe.agent.dto.pipeline import (
    CreatePipelineRequest,
    FunctionSpecRef,
    FunctionStepAddRequest,
    FunctionStepSpec,
    PipelineRef,
    PipelineSpec,
    PipelineValidationResult,
)
from arraypipe.agent.exceptions import AgentFacingErrorMixin
from arraypipe.agent.services.pipeline_authoring_validation import (
    pipeline_empty_warning,
    DuplicatePipelineStepIdError,
    UnknownPipelineIdError,
    _pipeline_id,
    _step_config_kwargs,
    _step_config_patches,
    _validate_callable_kwargs,
)
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.array_callable.invocation_contract_providers import normalize_authoring_kwargs
from arraypipe.config.pipeline_config import PipelineConfig
from arraypipe.io.pipeline_document import (
    PipelineDocument,
    PipelineDocumentCodec,
)
from arraypipe.array_steps.function_step import FunctionStep
from formbridge.contracts import AgentError
from python_introspect import JsonObject
import logging
from collections.abc import Iterator
from objectstate import set_global_config
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.array_pipeline.artifact_declarations import MissingArtifactInputError
from arraypipe.progress.types import ProgressEvent, ProgressQueue, set_progress_queue
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus
from formbridge.contracts import AgentWarning
from arraypipe.agent.dto.execution_artifact_plan_dto import (
    ArtifactPlanInspection,
    PipelineSourceArtifactPlanInspectionRequest,
)
from arraypipe.agent.services.artifact_plan_inspection_summary import (
    CompileInspectionResult,
)


class SourceMetadataError(ValueError):
    """Base class for dataset metadata contract failures."""


class PixelSizeUnavailableError(SourceMetadataError):
    """Raised when a dataset source cannot determine physical pixel size."""

    def __init__(self, image_path: str | Path) -> None:
        self.image_path = Path(image_path)
        super().__init__(f"Pixel size not found in TIFF metadata for {self.image_path}")


logger = logging.getLogger(__name__)


class AgentProgressQueue(ProgressQueue):
    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    def put(self, event: ProgressEvent) -> None:
        self.events.append(event)
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            f"{event.phase.name}: {event.status.name}: "
            f"{event.axis_id}: {event.step_name}: "
            f"{event.completed}/{event.total}",
        ).publish()


def _compile_inspection_in_process(
    *,
    dataset_root: Path,
    pipeline_document: PipelineDocument,
    axis_filter: tuple[str, ...],
    global_pipeline_config: GlobalPipelineConfig,
    progress_queue: AgentProgressQueue,
) -> CompileInspectionResult:
    """Publish the authoritative lifetime of the in-process inspection compiler."""
    EndpointStartupStatus(
        EndpointStartupPhase.PREPARING_CAPABILITIES,
        "Preparing source inspection compiler",
    ).publish()
    try:
        set_global_config(GlobalPipelineConfig, global_pipeline_config)
        orchestrator = PipelineOrchestrator(
            dataset_root=dataset_root,
            pipeline_config=pipeline_document.pipeline_config,
            progress_callback=None,
        )
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Initializing source workspace and metadata",
        ).publish()
        orchestrator.initialize()
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Compiling declared pipeline artifacts on the original main thread",
        ).publish()
        set_progress_queue(progress_queue)
        try:
            execution_bundle = orchestrator.compile_pipelines(
                pipeline_definition=pipeline_document.pipeline_steps,
                partition_values=list(axis_filter) or None,
                is_zmq_execution=True,
            )
            EndpointStartupStatus(
                EndpointStartupPhase.PREPARING_CAPABILITIES,
                "Projecting compiled source workspace",
            ).publish()
            result = CompileInspectionResult(
                execution_bundle=execution_bundle,
                source_workspace_projection=(
                    orchestrator.source_workspace_projection()
                ),
            )
        finally:
            set_progress_queue(None)
    except Exception:
        EndpointStartupStatus(
            EndpointStartupPhase.FAILED,
            "Source inspection compiler failed",
        ).publish()
        raise
    EndpointStartupStatus(
        EndpointStartupPhase.PREPARING_CAPABILITIES,
        "Source inspection compilation and source projection completed",
    ).publish()
    return result


class ArtifactPlanInspectionService:
    """Compile a pipeline document against a dataset and summarize the plan."""

    def __init__(
        self,
        *,
        path_policy: AgentPathPolicy,
        config_service: ConfigService,
        projection_service: ArtifactPlanProjectionService,
    ) -> None:
        self._path_policy = path_policy
        self._config_service = config_service
        self._projection_service = projection_service

    def _resolve_global_config(self, config_id: str | None) -> GlobalPipelineConfig:
        if config_id is None:
            return GlobalPipelineConfig()
        config = self._config_service.resolve_ref(config_id)
        if not isinstance(config, GlobalPipelineConfig):
            raise TypeError("global_config_id must resolve to GlobalPipelineConfig")
        return config

    def inspect(
        self,
        request: PipelineSourceArtifactPlanInspectionRequest,
    ) -> ArtifactPlanInspection:
        progress_queue = AgentProgressQueue()
        dataset_root = self._path_policy.assert_readable(request.dataset_path)
        axis_filter = request.axis_filter
        # Initialization persists workspace metadata even when nothing executes;
        # admit that write before the compiler creates metadata or locks.
        self._path_policy.assert_writable(dataset_root)
        for destination in workspace_metadata_config().managed_paths(dataset_root):
            self._path_policy.assert_writable(destination)
            # Atomic replacement stages temporary files next to the destination.
            self._path_policy.assert_writable(destination.parent)
        metadata_path = workspace_metadata_config().metadata_path(dataset_root)
        metadata_existed_before = metadata_path.exists()

        def failed(errors: tuple[AgentError, ...]) -> ArtifactPlanInspection:
            return ArtifactPlanInspection(
                schema_version=SCHEMA_VERSION,
                dataset_path=str(dataset_root),
                axis_filter=axis_filter,
                progress_event_count=len(progress_queue.events),
                warnings=tuple(
                    _compile_inspection_workspace_warnings(
                        metadata_path, metadata_existed_before
                    )
                ),
                errors=errors,
            )

        try:
            EndpointStartupStatus(
                EndpointStartupPhase.PREPARING_CAPABILITIES,
                "Resolving pipeline source document",
            ).publish()
            document = PipelineDocumentCodec.from_source(request.pipeline_source)
        except SyntaxError as exc:
            return failed(
                (_pipeline_document_error("pipeline_source_syntax_error", exc),)
            )
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            return failed(
                (_pipeline_document_error("pipeline_source_invalid_document", exc),)
            )
        try:
            compilation = _compile_inspection_in_process(
                dataset_root=dataset_root,
                pipeline_document=document,
                axis_filter=axis_filter,
                global_pipeline_config=self._resolve_global_config(
                    request.global_config_id
                ),
                progress_queue=progress_queue,
            )
        except AgentFacingErrorMixin as exc:
            return failed((exc.to_agent_error(),))
        except MissingArtifactInputError as exc:
            return failed(
                (
                    AgentError.from_exception(
                        "compile_inspection_missing_artifact_input",
                        exc,
                        hint=(
                            f"Step {exc.step_id} requires artifact input "
                            f"{exc.artifact_key!r}. Add an earlier FunctionStep that "
                            "declares that artifact output, configure source bindings that "
                            "provide it from the dataset workspace. Check the application's "
                            "function declarations and compile-before-execution guidance "
                            "before retrying artifact-plan."
                        ),
                    ),
                )
            )
        except PixelSizeUnavailableError as exc:
            return failed(
                (
                    AgentError.from_exception(
                        "compile_inspection_pixel_size_unavailable",
                        exc,
                        hint=(
                            "Inspect the dataset metadata and its warnings first. "
                            "Use the correct dataset root, initialize its workspace "
                            "when required, and provide physical pixel size metadata "
                            "before retrying compile inspection."
                        ),
                        path=str(exc.image_path),
                    ),
                )
            )
        except (OSError, LookupError, ValueError, TypeError, RuntimeError) as exc:
            return failed(
                (
                    AgentError.from_exception(
                        "compile_inspection_failed",
                        exc,
                        hint=(
                            "Check dataset metadata, the embedded pipeline config, and the external "
                            "global config before retrying compile inspection."
                        ),
                    ),
                )
            )
        return self._projection_service.from_compilation(
            dataset_path=str(dataset_root),
            axis_filter=axis_filter,
            compilation=compilation,
            progress_event_count=len(progress_queue.events),
            warnings=tuple(
                _compile_inspection_workspace_warnings(
                    metadata_path, metadata_existed_before
                )
            ),
        )


def _compile_inspection_workspace_warnings(
    metadata_path: Path,
    existed_before: bool,
) -> Iterator[AgentWarning]:
    if existed_before or not metadata_path.exists():
        return
    yield AgentWarning(
        code="compile_inspection_initialized_workspace",
        message=(
            "Compile inspection initialized workspace metadata at "
            f"{metadata_path}."
        ),
        hint=(
            "Raw dataset layouts can require virtual workspace metadata "
            "before compilation or execution. Inspect the dataset first "
            "to preview whether workspace preparation is required."
        ),
    )


def _pipeline_document_error(code: str, exception: Exception) -> AgentError:
    return AgentError.from_exception(
        code,
        exception,
        hint=(
            "Provide a pipeline document defining a typed pipeline_steps "
            "assignment. Omit pipeline_config only to use PipelineConfig(), or "
            "render an MCP draft with the application's pipeline-source tool."
        ),
    )



class PipelineAuthoringService:
    """Create and render FunctionStep pipelines from nominal specs."""

    def __init__(
        self,
        function_catalog: FunctionCatalogServiceABC,
        config_service: ConfigService | None = None,
    ) -> None:
        self._function_catalog = function_catalog
        self._config_service = config_service or ConfigService()
        self._pipelines: dict[str, PipelineSpec] = {}
        self._counter = count(1)
        self._step_counter = count(1)

    def create_pipeline(
        self,
        *,
        steps: Sequence[FunctionStepSpec] = (),
        pipeline_config_id: str | None = None,
    ) -> PipelineRef:
        resolved_pipeline_config_id = (
            self._config_service.create_default("pipeline").config_id
            if pipeline_config_id is None
            else self._validate_pipeline_config_id(pipeline_config_id)
        )
        pipeline_id = f"pipeline-{next(self._counter)}"
        spec = PipelineSpec(
            schema_version=SCHEMA_VERSION,
            pipeline_id=pipeline_id,
            pipeline_config_id=resolved_pipeline_config_id,
            steps=tuple(steps),
        )
        self._pipelines[pipeline_id] = spec
        return PipelineRef.for_id(pipeline_id)

    def create_pipeline_from_request(
        self,
        request: CreatePipelineRequest,
    ) -> PipelineRef:
        return self.create_pipeline(
            pipeline_config_id=request.pipeline_config_id,
        )

    def make_step_spec(
        self,
        *,
        function_id: str,
        name: str | None = None,
        kwargs: JsonObject | None = None,
        step_id: str | None = None,
        description: str | None = None,
        enabled: bool = True,
        debug_pause: bool = False,
        step_config_overrides: Mapping[str, JsonObject] | None = None,
    ) -> FunctionStepSpec:
        if kwargs is None:
            function_kwargs = {}
        else:
            function_kwargs = dict(kwargs)
        function = FunctionSpecRef(
            function_id=function_id,
            kwargs=function_kwargs,
        )
        detail = self._function_catalog.get(function_id)
        return FunctionStepSpec(
            step_id=step_id or f"step-{next(self._step_counter)}",
            name=name or detail.entry.name,
            functions=(function,),
            description=description,
            enabled=enabled,
            debug_pause=debug_pause,
            step_config_overrides=(
                {}
                if step_config_overrides is None
                else _step_config_patches(step_config_overrides)
            ),
        )

    def for_pipeline(
        self,
        pipeline_ref: PipelineRef | str,
    ) -> BoundAuthoredPipeline:
        """Bind pipeline authoring operations to one pipeline identifier."""
        return BoundAuthoredPipeline(self, _pipeline_id(pipeline_ref))

    def add_function_step_from_request(
        self,
        request: FunctionStepAddRequest,
    ) -> PipelineSpec:
        step_spec = self.make_step_spec(
            function_id=request.function_id,
            name=request.name,
            kwargs=request.kwargs,
            step_id=request.step_id,
            description=request.description,
            enabled=request.enabled,
            debug_pause=request.debug_pause,
            step_config_overrides=request.step_config_overrides,
        )
        return self.for_pipeline(request.pipeline_id).add_step(
            step_spec,
            index=request.index,
        )

    def _validate_pipeline_config_id(
        self,
        pipeline_config_id: str,
    ) -> str:
        pipeline_config = self._config_service.resolve_ref(pipeline_config_id)
        if not isinstance(pipeline_config, PipelineConfig):
            raise TypeError(
                "pipeline_config_id must resolve to PipelineConfig; "
                f"got {type(pipeline_config).__name__}."
            )
        return pipeline_config_id

    def _to_function_step(self, step_spec: FunctionStepSpec) -> FunctionStep:
        if not step_spec.functions:
            raise ValueError(f"FunctionStepSpec {step_spec.step_id!r} has no functions")

        step_config_kwargs = _step_config_kwargs(step_spec)
        return FunctionStep.from_step_config_kwargs(
            self._function_spec(step_spec.functions),
            name=step_spec.name,
            description=step_spec.description,
            enabled=step_spec.enabled,
            debug_pause=step_spec.debug_pause,
            step_config_kwargs=step_config_kwargs,
        )

    def _function_spec(self, refs: tuple[FunctionSpecRef, ...]):
        specs = [self._function_spec_item(ref) for ref in refs]
        if len(specs) == 1:
            return specs[0]
        return specs

    def _function_spec_item(self, ref: FunctionSpecRef):
        func = self._function_catalog.resolve(ref.function_id)
        encoded_kwargs = dict(ref.kwargs)
        _validate_callable_kwargs(ref.function_id, func, encoded_kwargs)
        contract = CallableContract.from_callable(func)
        kwargs = contract.decode_public_kwargs(encoded_kwargs)
        kwargs = normalize_authoring_kwargs(
            contract, kwargs,
        )
        if not kwargs:
            return func
        return (func, kwargs)


@dataclass(frozen=True, slots=True)
class BoundAuthoredPipeline:
    """Draft-pipeline operations bound to one authored pipeline identifier."""

    service: PipelineAuthoringService
    pipeline_id: str

    def spec(self) -> PipelineSpec:
        try:
            return self.service._pipelines[self.pipeline_id]
        except KeyError as exc:
            raise UnknownPipelineIdError(self.pipeline_id) from exc

    def ref(self) -> PipelineRef:
        self.spec()
        return PipelineRef.for_id(self.pipeline_id)

    def add_step(
        self,
        step_spec: FunctionStepSpec,
        *,
        index: int | None = None,
    ) -> PipelineSpec:
        current = self.spec()
        steps = list(current.steps)
        if any(step.step_id == step_spec.step_id for step in steps):
            raise DuplicatePipelineStepIdError(step_spec.step_id)
        if index is None:
            steps.append(step_spec)
        else:
            steps.insert(index, step_spec)
        updated = replace(current, steps=tuple(steps))
        self.service._pipelines[updated.pipeline_id] = updated
        return updated

    def validate(self) -> PipelineValidationResult:
        ref = self.ref()
        spec = self.spec()
        warnings = (pipeline_empty_warning(),) if not spec.steps else ()
        errors: tuple[AgentError, ...] = ()
        try:
            self.to_function_steps()
        except AgentFacingErrorMixin as exc:
            errors = (exc.to_agent_error(),)
        except (OSError, LookupError, RuntimeError, TypeError, ValueError) as exc:
            errors = (AgentError.from_exception("pipeline_invalid", exc),)
        return PipelineValidationResult(
            schema_version=SCHEMA_VERSION,
            valid=not errors,
            pipeline_ref=ref,
            errors=errors,
            warnings=warnings,
        )

    def to_function_steps(self) -> list[FunctionStep]:
        return list(self.to_pipeline_document().pipeline_steps)

    def to_pipeline_document(self) -> PipelineDocument:
        spec = self.spec()
        steps = [self.service._to_function_step(step_spec) for step_spec in spec.steps]
        normalized_steps = FunctionStepTransportAuthority.normalize_pipeline(steps)
        pipeline_config = self.service._config_service.resolve_ref(
            spec.pipeline_config_id
        )
        if not isinstance(pipeline_config, PipelineConfig):
            raise TypeError(
                "PipelineSpec.pipeline_config_id must resolve to PipelineConfig; "
                f"got {type(pipeline_config).__name__}."
            )
        return PipelineDocumentCodec.from_values(
            pipeline_config=pipeline_config,
            pipeline_steps=normalized_steps,
        )

    def render_source(
        self,
        *,
        clean: bool = True,
    ) -> RenderedSource:
        document = self.to_pipeline_document()
        return RenderedSource(
            schema_version=SCHEMA_VERSION,
            title=f"{self.pipeline_id} source",
            source=PipelineDocumentCodec.render(
                document,
                clean_mode=clean,
            ),
        )



class AgentPathDatasetAccess(DatasetAccess):
    """An agent session reads and writes only under its path policy's roots."""

    def __init__(self, path_policy: AgentPathPolicy) -> None:
        self._path_policy = path_policy

    def require_readable(self, root: Path) -> Path:
        return self._path_policy.assert_readable(root)

    def initializes_in_place(self, root: Path) -> bool:
        """In place only when the policy and the filesystem both allow it."""

        try:
            dataset_root = self._path_policy.assert_writable(root)
            for destination in workspace_metadata_config().managed_paths(dataset_root):
                self._path_policy.assert_writable(destination)
                # Atomic replacement stages temporary files next to the destination.
                self._path_policy.assert_writable(destination.parent)
        except AgentPathPolicyError:
            return False
        return super().initializes_in_place(dataset_root)

    def require_writable(self, path: Path) -> Path:
        return self._path_policy.assert_writable(path)


class AgentContext:
    """One agent server's services, each built on first use.

    A capability names the service it calls; an application's context
    subclass declares the services its own capabilities need as further
    cached properties. A test or embedding replaces a service by assigning it
    before first use.
    """

    @cached_property
    def artifact_plan_service(self) -> ArtifactPlanInspectionService:
        return ArtifactPlanInspectionService(
            path_policy=self.path_policy,
            config_service=self.config_service,
            projection_service=self.artifact_plan_projection_service,
        )

    def __init__(
        self,
        *,
        path_policy: AgentPathPolicy,
        session_transport_config: CheckoutZMQConfig,
    ) -> None:
        self.path_policy = path_policy
        self.session_transport_config = session_transport_config
        self.main_thread: MainThread = CallerThread()

    @classmethod
    def coerce_optional(cls, candidate: object) -> AgentContext | None:
        """Return ``candidate`` when it is an AgentContext, else None (for test doubles)."""
        return candidate if isinstance(candidate, cls) else None

    def bind_main_thread(self, main_thread: MainThread) -> None:
        """Where the session runs work that touches ObjectState (the MCP main thread)."""

        self.main_thread = main_thread

    @cached_property
    def session(self) -> Session:
        """The headless session every session tool acts on."""

        return AgentProfile.active().session_type(
            transport_config=self.session_transport_config,
            global_config=GlobalPipelineConfig(),
            main_thread=self.main_thread,
            dataset_access=AgentPathDatasetAccess(self.path_policy),
        )

    def execution_endpoint(self) -> CheckoutZMQConfig:
        """The execution server the function catalog talks to, read when the catalog is built.

        The session's transport by default; an application with a GUI that
        publishes its live endpoint overrides this.
        """

        return self.session_transport_config

    @cached_property
    def endpoint_function_catalog(self) -> EndpointFunctionCatalogServiceABC:
        """The function catalog of the execution server at ``execution_endpoint()``."""

        endpoint = self.execution_endpoint()
        return ZMQFunctionCatalogService(lambda: endpoint, path_policy=self.path_policy)

    @cached_property
    def function_catalog(self) -> FunctionCatalogServiceABC:
        return self.endpoint_function_catalog

    @cached_property
    def architecture_service(self) -> ArchitectureProjectionService:
        return ArchitectureProjectionService()

    @cached_property
    def artifact_plan_projection_service(self) -> ArtifactPlanProjectionService:
        return ArtifactPlanProjectionService()

    @cached_property
    def config_service(self) -> ConfigService:
        return ConfigService()

    def create_object_state_field_help_service(
        self, ui_bridge_service: UiBridgeService
    ) -> ObjectStateFieldHelpService:
        """Build typed ObjectState field help against this endpoint's function catalog."""

        return ObjectStateFieldHelpService(ui_bridge_service, self.function_catalog)

    @cached_property
    def knowledge_base_service(self) -> KnowledgeBaseService:
        return KnowledgeBaseService()

    @cached_property
    def runtime_server_service(self) -> RuntimeServerService:
        return RuntimeServerService(path_policy=self.path_policy)

    @cached_property
    def viewer_endpoint_discovery_service(self) -> ViewerEndpointDiscoveryService:
        return ViewerEndpointDiscoveryService()

    @cached_property
    def pipeline_service(self) -> PipelineAuthoringService:
        return PipelineAuthoringService(self.function_catalog, self.config_service)

    @cached_property
    def authoring_context_service(self) -> AgentAuthoringContextService:
        return AgentAuthoringContextService(
            self.function_catalog,
            self.config_service,
            self.knowledge_base_service,
        )

    @cached_property
    def ui_bridge_service(self) -> UiBridgeService:
        return ApplicationUiBridgeService(path_policy=self.path_policy)

    @cached_property
    def object_state_field_help_service(self) -> ObjectStateFieldHelpService:
        return self.create_object_state_field_help_service(self.ui_bridge_service)

    @cached_property
    def viewer_window_service(self) -> ViewerWindowService:
        return ViewerWindowService(path_policy=self.path_policy)

    @cached_property
    def dataset_inspection_service(self) -> DatasetInspectionService:
        return DatasetInspectionService(self.path_policy)

    @cached_property
    def dataset_streaming_service(self) -> DatasetStreamingService:
        return DatasetStreamingService(
            self.dataset_inspection_service,
            self.ui_bridge_service,
        )

    @cached_property
    def selected_dataset_service(self) -> SelectedDatasetService:
        return SelectedDatasetService(
            self.ui_bridge_service,
            self.dataset_inspection_service,
            self.dataset_streaming_service,
        )


class HostedAgentContext(AgentContext):
    """Hosted MCP context backed by a self-contained in-process function catalog."""

    @cached_property
    def function_catalog(self) -> FunctionCatalogServiceABC:
        return LocalFunctionCatalogService()
