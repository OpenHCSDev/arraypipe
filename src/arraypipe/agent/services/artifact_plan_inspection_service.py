"""Compile a pipeline document in-process and summarize its artifact plan."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from objectstate import set_global_config

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.exceptions import AgentFacingErrorMixin
from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.agent.services.config_service import ConfigService
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.io.pipeline_document import PipelineDocument, PipelineDocumentCodec
from arraypipe.dataset_sources.workspace_metadata_config import workspace_metadata_config
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.array_pipeline.artifact_declarations import MissingArtifactInputError
from arraypipe.progress.types import ProgressEvent, ProgressQueue, set_progress_queue
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus

from formbridge.contracts import AgentError, AgentWarning
from arraypipe.agent.dto.execution_artifact_plan_dto import (
    ArtifactPlanInspection,
    PipelineSourceArtifactPlanInspectionRequest,
)
from arraypipe.agent.services.artifact_plan_inspection_summary import (
    ArtifactPlanProjectionService,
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


@dataclass(frozen=True, slots=True)
class CompileInspectionInput:
    dataset_root: Path
    pipeline_document: PipelineDocument
    axis_filter: tuple[str, ...]
    global_pipeline_config: GlobalPipelineConfig
    progress_queue: AgentProgressQueue


class CompileInspectionGatewayABC(ABC):
    def compile(self, request: CompileInspectionInput) -> CompileInspectionResult:
        """Publish the authoritative lifetime of any inspection compiler hook."""
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Preparing source inspection compiler",
        ).publish()
        try:
            result = self._compile(request)
        except Exception:
            EndpointStartupStatus(
                EndpointStartupPhase.FAILED, "Source inspection compiler failed",
            ).publish()
            raise
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Source inspection compilation and source projection completed",
        ).publish()
        return result

    @abstractmethod
    def _compile(self, request: CompileInspectionInput) -> CompileInspectionResult:
        raise NotImplementedError


class InProcessCompileInspectionGateway(CompileInspectionGatewayABC):
    def _compile(self, request: CompileInspectionInput) -> CompileInspectionResult:
        set_global_config(
            GlobalPipelineConfig,
            request.global_pipeline_config,
        )
        orchestrator = PipelineOrchestrator(
            dataset_root=request.dataset_root,
            pipeline_config=request.pipeline_document.pipeline_config,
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
        set_progress_queue(request.progress_queue)
        try:
            execution_bundle = orchestrator.compile_pipelines(
                pipeline_definition=request.pipeline_document.pipeline_steps,
                partition_values=list(request.axis_filter) or None,
                is_zmq_execution=True,
            )
            EndpointStartupStatus(
                EndpointStartupPhase.PREPARING_CAPABILITIES,
                "Projecting compiled source workspace",
            ).publish()
            return CompileInspectionResult(
                execution_bundle=execution_bundle,
                source_workspace_projection=(
                    orchestrator.source_workspace_projection()
                ),
            )
        finally:
            set_progress_queue(None)


@dataclass(frozen=True, slots=True)
class GlobalConfigSelection:
    config_id: str | None

    def resolve(self, config_service: ConfigService) -> GlobalPipelineConfig:
        if self.config_id is None:
            return GlobalPipelineConfig()
        config = config_service.resolve_ref(self.config_id)
        if not isinstance(config, GlobalPipelineConfig):
            raise TypeError("global_config_id must resolve to GlobalPipelineConfig")
        return config


class ArtifactPlanInspectionService:
    """Compile a pipeline document against a dataset and summarize the plan."""

    def __init__(
        self,
        *,
        path_policy: AgentPathPolicy,
        config_service: ConfigService,
        projection_service: ArtifactPlanProjectionService,
        compile_inspection_gateway: CompileInspectionGatewayABC | None = None,
    ) -> None:
        self._path_policy = path_policy
        self._config_service = config_service
        self._projection_service = projection_service
        self._compile_inspection_gateway = (
            compile_inspection_gateway or InProcessCompileInspectionGateway()
        )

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
            compilation = self._compile_inspection_gateway.compile(
                CompileInspectionInput(
                    dataset_root=dataset_root,
                    pipeline_document=document,
                    axis_filter=axis_filter,
                    global_pipeline_config=GlobalConfigSelection(
                        request.global_config_id
                    ).resolve(self._config_service),
                    progress_queue=progress_queue,
                )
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
