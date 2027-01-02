"""Kernel execution server built on zmqruntime ExecutionServer."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from functools import partial
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.array_callable.registry_service import RegistryService
from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig
from arraypipe.dataset_sources.dataset_roots import DatasetRootRule
from arraypipe.dataset_sources.discovery import discover_domain_registries
from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.debug.debug_execution_policies import DebugExecutionPolicy
from arraypipe.debug.debug_runtime import DebugExecutionConfig
from arraypipe.io.pipeline_document import PipelineDocumentCodec
from arraypipe.execution.cancellation import ExecutionCancelledError
from arraypipe.orchestrator.fork_worker_lane_runners import PreparedForkWorkerLaneRunner
from arraypipe.orchestrator.compiled_invocation import CompiledBundleInvocation, CompiledInvocation
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.progress.types import ProgressEvent, ProgressExecutionContext
from arraypipe.runtime.environment_provenance import RuntimeEnvironmentSnapshot
from arraypipe.runtime.zmq.application_endpoint import ApplicationImportRootEndpoint
from arraypipe.runtime.zmq.zmq_auxiliary_params import (
    ZMQAuxiliaryExecutionParams,
    ZMQAuxiliaryParamField,
)
from arraypipe.runtime.zmq.zmq_compilation import (
    ZMQCompilationRequest,
    ZMQCompileArtifactRecord,
)
from arraypipe.runtime.zmq.zmq_control import (
    handle_zmq_control_message,
    handles_zmq_control_message,
    ZMQControlRequestContext,
)
from arraypipe.runtime.zmq.zmq_execution_signature import (
    ExecutionConfigBundle,
    ZMQExecutionIdentity,
    ZMQExecutionRequestPayload,
)
from arraypipe.runtime.zmq.zmq_progress import (
    ZMQCompilerProgressQueue,
    ZMQProgressEmitter,
)
from arraypipe.array_steps.function_step import FunctionStep
from polystore import cleanup_backend_connections
from polystore.base import (
    ensure_storage_registry,
    reset_memory_backend,
    storage_registry,
)
from zmqruntime.config import TransportMode
from zmqruntime.execution import ExecutionServer
from zmqruntime.messages import (
    ExecuteRequest,
    ExecutionRecord,
    ExecutionStatus,
    StatusRequest,
)
from zmqruntime.startup import EndpointStartupStatusCallback

from arraypipe.config.zmq_config import CheckoutZMQConfig
from objectstate import set_global_config
from objectstate.object_state import ObjectState
from objectstate.object_state_registry import ObjectStateRegistry
from arraypipe.application import ACTIVE_APPLICATION_ZMQ_CONFIG, Application
from concurrent.futures import ThreadPoolExecutor
from dataclasses import field
from multiprocessing.queues import Queue
from python_introspect import project_dataclass
from arraypipe.orchestrator.bundle_execution import BundleExecutionControls, execute_bundle_request
from arraypipe.orchestrator.compiled_invocation import CompiledInvocation
from arraypipe.orchestrator.bundle_execution_results import (
    BundleExecutionExtras,
    BundleExecutionResults,
    BundleExecutionTargetFields,
)
from zmqruntime.execution.logs import ExecutionWorkerLogIdentity
from typing import Any
from arraypipe.execution.execution_state import ExecutionOutputSummary
from zmqruntime.messages import (
    MessageFields,
    ResponseType,
)
from python_introspect import to_jsonable


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ZMQResultsSummaryEnricher:
    """Projects output-dataset metadata into execution summaries."""

    active_executions: dict[str, Any]

    def attach(
        self,
        *,
        execution_id: str,
        record: Any,
        execution_payload: dict | None = None,
    ) -> None:
        if record.status != ExecutionStatus.COMPLETE.value:
            return

        summary = record.results_summary
        if not isinstance(summary, dict):
            summary = {}
            record.results_summary = summary

        output_summary = record.get_extra(
            ExecutionOutputSummary.EXECUTION_RECORD_KEY
        )
        if output_summary is None:
            output_summary = ExecutionOutputSummary()
        elif not isinstance(output_summary, ExecutionOutputSummary):
            raise TypeError(
                "Execution output-dataset metadata must use "
                f"{ExecutionOutputSummary.__name__}."
            )
        observation_export_path = record.get_extra(
            ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_PATH.value
        )
        observation_export_scope = record.get_extra(
            ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_SCOPE.value
        )
        compiled_execution_extras = record.get_extra(
            BundleExecutionExtras.EXECUTION_RECORD_KEY
        )
        if compiled_execution_extras is not None and not isinstance(
            compiled_execution_extras,
            BundleExecutionExtras,
        ):
            raise TypeError(
                "Compiled execution metadata must use "
                f"{BundleExecutionExtras.__name__}."
            )
        summary.update(output_summary.results_summary_fields())
        if observation_export_path:
            summary[ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_PATH.value] = str(
                observation_export_path
            )
            if observation_export_scope is not None:
                summary[
                    ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_SCOPE.value
                ] = str(observation_export_scope)
        if (
            compiled_execution_extras is not None
            and compiled_execution_extras.viewer_states_by_port
        ):
            summary[BundleExecutionExtras.RESULTS_SUMMARY_KEY] = to_jsonable(
                compiled_execution_extras.viewer_states_by_port
            )
        if isinstance(execution_payload, dict):
            execution_payload[MessageFields.RESULTS_SUMMARY] = summary

        logger.info(
            "[%s] Attached results_summary extras: output_dataset_root=%s auto_add=%s observation=%s",
            execution_id,
            output_summary.output_dataset_root,
            output_summary.auto_add_output_dataset,
            summary.get(ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_PATH.value),
        )

    def attach_to_status_response(
        self,
        *,
        execution_id: str | None,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        if response.get(MessageFields.STATUS) != ResponseType.OK.value:
            return response
        if not execution_id:
            return response

        record = self.active_executions[execution_id]
        execution_payload = response.get(MessageFields.EXECUTION)
        self.attach(
            execution_id=execution_id,
            record=record,
            execution_payload=(
                execution_payload if isinstance(execution_payload, dict) else None
            ),
        )
        return response


@dataclass(frozen=True, slots=True)
class ZMQWorkerCleanup:
    """Cancel the exact execution resources owned by existing orchestrators."""

    active_executions: dict[str, Any]

    def cancel_execution(self, execution_id: str) -> int:
        """Cancel one execution and count its terminated worker processes."""

        record = self.active_executions.get(execution_id)
        if record is None:
            return 0
        orchestrator = record.get_extra("orchestrator")
        if orchestrator is None:
            return 0
        logger.info("[%s] Requesting graceful cancellation...", execution_id)
        return orchestrator.cancel_execution()

    def cancel_orchestrators(self) -> int:
        terminated = 0
        errors: list[Exception] = []
        for execution_id in tuple(self.active_executions):
            try:
                terminated += self.cancel_execution(execution_id)
            except Exception as error:
                errors.append(error)
                logger.warning(
                    "[%s] Graceful cancellation failed: %s",
                    execution_id,
                    error,
                )
        if errors:
            raise errors[0]
        return terminated



logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQWorkerExecutionRequest(BundleExecutionTargetFields):
    """Inputs needed to run compiled pipeline work under the ZMQ server."""

    invocation: CompiledInvocation
    execution_bundle: CompiledExecutionBundle = field(init=False)
    execution_id: str
    orchestrator: PipelineOrchestrator
    progress_context: ProgressExecutionContext
    active_execution_record: ExecutionRecord
    forward_worker_progress: Callable[[Queue], None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "execution_bundle", self.invocation.execution_bundle)

    def execute(self) -> BundleExecutionResults:
        """Return only after execution resources and progress forwarding finish."""
        log_dir = Application.active().xdg_paths().log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)

        execution_bundle = self.execution_bundle
        worker_start_plan = execution_bundle.runtime_environment.worker_start
        logger.info(
            "[%s] Worker start method requested=%s resolved=%s reason=%s",
            self.execution_id,
            worker_start_plan.requested.value,
            worker_start_plan.resolved.value,
            worker_start_plan.reason,
        )

        worker_progress_queue = worker_start_plan.multiprocessing_context().Queue()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-progress") as progress_workers:
            progress_forwarder = progress_workers.submit(
                self.forward_worker_progress, worker_progress_queue,
            )
            try:
                self.raise_if_cancelled("before starting workers")
                logger.info(
                    "[%s] Passing %d compiled step(s) to worker execution",
                    self.execution_id,
                    len(execution_bundle.pipeline_definition),
                )
                execution_results: BundleExecutionResults = (
                    execute_bundle_request(
                        self.orchestrator,
                        self.invocation.create_request(
                            project_dataclass(
                                BundleExecutionControls,
                                self.progress_context,
                                max_workers=None,
                                visualizer=None,
                                log_file_base=str(ExecutionWorkerLogIdentity.base_path(log_dir, self.execution_id)),
                                progress_queue=worker_progress_queue,
                                runtime_observation_mode=self.runtime_observation_mode,
                                debug_execution_policy=self.debug_execution_policy,
                                prepared_worker_runner=self.prepared_worker_runner,
                            )
                        ),
                    )
                )
                self.active_execution_record.set_extra(
                    BundleExecutionExtras.EXECUTION_RECORD_KEY,
                    execution_results.extras,
                )
                return execution_results
            finally:
                worker_progress_queue.put(None)
                progress_forwarder.result()

    def raise_if_cancelled(self, phase: str) -> None:
        if self.active_execution_record.status == ExecutionStatus.CANCELLED.value:
            logger.info(
                "[%s] Execution cancelled %s, aborting",
                self.execution_id,
                phase,
            )
            raise ExecutionCancelledError("Execution cancelled by user")


@dataclass(frozen=True, slots=True)
class ZMQOrchestratorEnvironment:
    """Prepared execution environment for one ZMQ orchestrator run."""

    debug_execution_policy: DebugExecutionPolicy
    debug_execution_config: DebugExecutionConfig | None
    dataset_root: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQOrchestratorEnvironmentRequest(ZMQExecutionIdentity):
    """Inputs needed to prepare the worker execution environment."""

    execution_id: str
    debug_execution_config: DebugExecutionConfig | None

    def prepare(self) -> ZMQOrchestratorEnvironment:

        reset_memory_backend()

        debug_execution_policy = DebugExecutionPolicy.from_config(
            self.debug_execution_config
        )

        return ZMQOrchestratorEnvironment(
            debug_execution_policy=debug_execution_policy,
            debug_execution_config=self.debug_execution_config,
            dataset_root=self.prepared_dataset_root(storage_registry),
        )

    def prepared_dataset_root(self, storage_registry) -> str:
        dataset_root = self.requested_dataset_root
        return DatasetRootRule.for_dataset(dataset_root).prepare_storage(
            dataset_root, storage_registry
        )


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ZMQExecutionContext:
    """Request context shared by compile and execution completion phases."""

    execution_id: str
    request_payload: ZMQExecutionRequestPayload
    pipeline_steps: list[FunctionStep]
    configs: ExecutionConfigBundle

    @property
    def pipeline_config(self) -> PipelineConfig:
        return self.configs.pipeline

    @property
    def subject_id(self) -> str:
        return self.request_payload.subject_id

    @property
    def auxiliary_params(self) -> ZMQAuxiliaryExecutionParams:
        return ZMQAuxiliaryExecutionParams.from_transport(
            self.request_payload.config_transport.config_params
        )

    def validate_compile_request(self) -> None:
        if self.request_payload.compile_only and self.request_payload.compile_artifact_id:
            raise ValueError("compile_only and compile_artifact_id cannot both be set")

    def create_compilation_request(self, request: ZMQCompilationRequest) -> ZMQCompilationRequest:
        """Construct the request member belonging to this admitted execution context."""
        return request

    def progress_context(self) -> ProgressExecutionContext:
        return ProgressExecutionContext(
            execution_id=self.execution_id, subject_id=self.subject_id
        )

    def for_request_context_execute_with_orchestrator(self, owner: ZMQExecutionServer):
        """Handle request_context presence for ZMQExecutionServer._execute_with_orchestrator."""
        return owner._compiled_artifacts[self.request_payload.compile_artifact_id].compilation.execution_bundle if self.request_payload.compile_artifact_id is not None else None

    def for_request_context_resolve_compilation(self, owner: ZMQExecutionServer) -> None:
        """Handle request_context presence for ZMQExecutionServer._resolve_compilation."""
        if self.request_payload.compile_artifact_id is not None:
            owner._cleanup_compiled_artifacts()


class ZMQExecutionServer(ApplicationImportRootEndpoint, ExecutionServer):
    """The kernel's ZMQ execution server: compiles and runs submitted pipelines.

    An application's server subclasses it to add its own services, control
    context and pipeline-source preparation.
    """

    _server_type = "execution"

    def __init__(
        self,
        port: int | None = None,
        host: str | None = None,
        log_file_path: str | None = None,
        transport_mode: TransportMode | None = None,
        config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ):
        config = config.resolved()
        super().__init__(
            port=config.default_port if port is None else port,
            host=config.server_host if host is None else host,
            log_file_path=log_file_path,
            transport_mode=(
                config.transport_mode if transport_mode is None else transport_mode
            ),
            config=config,
            application=Application.active().endpoint_application(),
        )
        self._compile_status: str | None = None
        self._compile_message: str | None = None
        self._compile_status_expires_at: float | None = None
        self._worker_assignments_by_execution: dict[str, dict[str, list[str]]] = {}
        self._compiled_artifacts: dict[str, ZMQCompileArtifactRecord] = {}
        self._compiled_artifact_ttl_seconds = config.compiled_artifact_ttl_seconds
        self._server_environment = RuntimeEnvironmentSnapshot.current()
        self._prepared_worker_runner: PreparedForkWorkerLaneRunner | None = None

    def prepare_runtime_capabilities(
        self,
        status_callback: EndpointStartupStatusCallback | None = None,
    ) -> None:
        """Prepare what a first request would otherwise run once.

        The storage backend registry and the family registries that domains
        extend are completed by their owners here, so workers forked after
        this inherit them and no request pays for them.
        """
        del status_callback
        ensure_storage_registry()
        discover_domain_registries()
        self._prepare_worker_resources()

    @classmethod
    def prepare_capabilities(cls) -> None:
        """Prepare native callable declarations in the dedicated child interpreter.

        Every execution server compiles these callables. Applications must not
        need another forwarding subclass merely to make its catalog available.
        """
        RegistryService.prepare_in_current_process()

    def start(self) -> None:
        self.prepare_runtime_capabilities()
        super().start()

    def control_request_context(self) -> ZMQControlRequestContext:
        """Server-owned resources the registered control strategies read."""
        return ZMQControlRequestContext(compiled_artifacts=self._compiled_artifacts)

    def prepare_pipeline_source(self, pipeline_code: str) -> None:
        """Make what a submitted pipeline source imports available before it runs.

        The kernel's own declarations are importable already; an application's
        server extends this for libraries it loads on demand.
        """
        del pipeline_code

    def _prepare_worker_resources(self) -> None:
        """Prepare inherited workers before endpoint execution threads start."""
        if self._prepared_worker_runner is not None:
            return
        if "fork" not in multiprocessing.get_all_start_methods():
            return
        capacity = (
            len(os.sched_getaffinity(0))
            if sys.platform.startswith("linux")
            else (os.cpu_count() or 1)
        )
        runner = PreparedForkWorkerLaneRunner(
            multiprocessing_context=multiprocessing.get_context("fork"),
            capacity=capacity,
        )
        try:
            runner.prepare()
        except BaseException:
            runner.close()
            raise
        self._prepared_worker_runner = runner

    def stop(self) -> None:
        """Stop transport and every exact process resource owned by this server."""

        self._running = False
        try:
            try:
                ZMQWorkerCleanup(self.active_executions).cancel_orchestrators()
            finally:
                if self._prepared_worker_runner is not None:
                    self._prepared_worker_runner.close()
                    self._prepared_worker_runner = None
        finally:
            try:
                super().stop()
            finally:
                cleanup_backend_connections(include_process_resources=True)

    def handle_control_message(self, message):
        if handles_zmq_control_message(message):
            self._cleanup_compiled_artifacts()
            return handle_zmq_control_message(message, self.control_request_context())
        return super().handle_control_message(message)

    def _set_compile_status(
        self, status: str, message: str | None = None, ttl_seconds: float = 4.0
    ) -> None:
        self._compile_status = status
        self._compile_message = message
        self._compile_status_expires_at = time.time() + ttl_seconds

    def _get_compile_status(self) -> tuple[str | None, str | None]:
        if self._compile_status_expires_at is None:
            return None, None
        if time.time() > self._compile_status_expires_at:
            self._compile_status = None
            self._compile_message = None
            self._compile_status_expires_at = None
            return None, None
        return self._compile_status, self._compile_message

    def _cleanup_compiled_artifacts(self) -> None:
        now = time.time()
        expired_ids = [
            artifact_id
            for artifact_id, artifact in self._compiled_artifacts.items()
            if now - artifact.created_at > self._compiled_artifact_ttl_seconds
        ]
        for artifact_id in expired_ids:
            del self._compiled_artifacts[artifact_id]
        if expired_ids:
            logger.info("Cleaned up %d expired compile artifact(s)", len(expired_ids))

    def _create_pong_response(self):
        self._cleanup_compiled_artifacts()
        compile_status, compile_message = self._get_compile_status()
        return replace(
            super()._create_pong_response(),
            compile_status=compile_status,
            compile_message=compile_message,
        )

    def _enqueue_progress(self, event: ProgressEvent) -> None:
        self.send_progress_update(event.to_dict())

    def _forward_worker_progress(self, worker_queue) -> None:
        """Publish worker progress with the execution's lane topology attached."""

        while (event := worker_queue.get()) is not None:
            assignments = self._worker_assignments_for_execution(event.execution_id)
            # Axisless events are owned by the parent execution lifecycle, not
            # by a worker lane. They carry topology but never a worker claim.
            if event.axis_id:
                self._require_worker_claim(event, assignments)
            else:
                event.require_no_worker_claim()
            self._enqueue_progress(
                event.with_worker_topology(
                    worker_assignments=assignments,
                    partition_values=sorted(
                        axis_id
                        for assigned_axes in assignments.values()
                        for axis_id in assigned_axes
                    ),
                )
            )

    @staticmethod
    def _require_worker_claim(
        event: ProgressEvent,
        assignments: dict[str, list[str]],
    ) -> None:
        """A lane event must name a planned lane and exactly that lane's values."""

        if event.worker_slot not in assignments:
            raise ValueError(
                f"Unknown worker_slot {event.worker_slot!r}. "
                f"Expected one of: {list(assignments)}"
            )
        expected = assignments[event.worker_slot]
        if sorted(event.owned_partition_values or ()) != sorted(expected):
            raise ValueError(
                f"Invalid worker claim for {event.worker_slot}: expected={expected}, "
                f"got={event.owned_partition_values}"
            )

    def _worker_assignments_for_execution(
        self,
        execution_id: str,
    ) -> dict[str, list[str]]:
        if execution_id not in self._worker_assignments_by_execution:
            raise ValueError(
                f"Missing worker assignments for execution_id={execution_id}"
            )
        return self._worker_assignments_by_execution[execution_id]

    def _get_worker_info(self):
        """Return raw worker info (no enrichment).

        Worker axis_id comes from progress tracker, not from ping responses.
        Ping is for process tracking (CPU, memory), not application state.
        """
        return super()._get_worker_info()

    def _attach_results_summary_extras(
        self, execution_id: str, record, execution_payload: dict | None = None
    ) -> None:
        ZMQResultsSummaryEnricher(self.active_executions).attach(
            execution_id=execution_id,
            record=record,
            execution_payload=execution_payload,
        )

    def finalize_execution_record(self, record: ExecutionRecord) -> None:
        """Attach summary fields before terminal status is published."""
        try:
            self._attach_results_summary_extras(
                execution_id=record.execution_id, record=record
            )
        except Exception as e:
            logger.warning(
                "[%s] Failed to attach output_dataset_root to results_summary: %s",
                record.execution_id,
                e,
            )

    def handle_status(self, msg):
        response = super().handle_status(msg)
        return ZMQResultsSummaryEnricher(
            self.active_executions
        ).attach_to_status_response(
            execution_id=StatusRequest.from_dict(msg).execution_id,
            response=response,
        )

    def execute_task(self, execution_id: str, request: ExecuteRequest):
        return self._execute_pipeline(
            execution_id,
            ZMQExecutionRequestPayload.from_execute_request(request),
        )

    def _execute_pipeline(
        self,
        execution_id: str,
        request_payload: ZMQExecutionRequestPayload,
    ):
        logger.info("[%s] Starting subject %s", execution_id, request_payload.subject_id)

        request_payload.compile_control.validate()
        self._cleanup_compiled_artifacts()
        artifact = request_payload.resolve_compiled_artifact(self._compiled_artifacts)
        if artifact is not None:
            auxiliary = ZMQAuxiliaryExecutionParams.from_transport(
                request_payload.config_transport.config_params
            )
            retain = self._retain_compile_artifact(auxiliary.debug_execution_config)
            artifact.require_compatible_request(
                subject_id=request_payload.subject_id,
                signature=(
                    request_payload.debug_replay_signature
                    if retain
                    else request_payload.compilation_signature
                ),
                retain_compile_artifact=retain,
            )
            return self._execute_with_orchestrator(
                ZMQExecutionContext(
                    execution_id=execution_id,
                    request_payload=request_payload,
                    pipeline_steps=list(
                        artifact.compilation.execution_bundle.pipeline_definition
                    ),
                    configs=artifact.configs,
                )
            )


        self.prepare_pipeline_source(request_payload.pipeline_code)

        module_name = f"{Application.active().name}_zmq_pipeline_{request_payload.pipeline_sha}"
        module = ModuleType(module_name)
        module.__file__ = f"<{module_name}>"
        sys.modules[module_name] = module
        try:
            exec(
                compile(
                    request_payload.pipeline_code,
                    module.__file__,
                    "exec",
                ),
                module.__dict__,
            )
        finally:
            sys.modules.pop(module_name, None)
        pipeline_document = PipelineDocumentCodec.from_namespace(module.__dict__)
        resolved_config = self._resolve_request_config(
            request_payload,
            pipeline_document.pipeline_config,
        )
        request_context = ZMQExecutionContext(
            execution_id=execution_id,
            request_payload=request_payload,
            pipeline_steps=pipeline_document.pipeline_steps,
            configs=resolved_config,
        )
        request_context.validate_compile_request()
        logger.info(
            "[%s] Request received: subject=%s compile_only=%s artifact_id=%s step_count=%d pipeline_sha=%s request_sig=%s",
            execution_id,
            request_context.subject_id,
            request_context.request_payload.compile_only,
            request_context.request_payload.compile_artifact_id,
            len(request_context.pipeline_steps),
            request_context.request_payload.pipeline_sha,
            request_context.request_payload.request_signature[:12],
        )

        try:
            return self._execute_with_orchestrator(request_context)
        except ExecutionCancelledError:
            raise
        except Exception as e:
            if request_payload.compile_only:
                self._set_compile_status("compile failed", str(e))
            raise

    def _resolve_request_config(
        self,
        request_payload: ZMQExecutionRequestPayload,
        pipeline_config: PipelineConfig,
    ) -> ExecutionConfigBundle:
        return request_payload.for_request_payload_resolve_request_config(pipeline_config)

    def admit_execution_request(
        self,
        request_context: ZMQExecutionContext,
    ) -> object:
        """Validate and admit an incoming execution request once before workspace preparation."""
        del request_context
        return ()

    def resolve_execution_global_config(
        self,
        request_context: ZMQExecutionContext,
        admitted: object,
    ) -> GlobalPipelineConfig:
        """Resolve the authoritative ``GlobalPipelineConfig`` for a fresh execution."""
        del admitted
        resolved_config, _ = ObjectState.resolve_saved_object(
            request_context.pipeline_config,
            ancestor_objects_with_scopes=(
                ObjectStateRegistry.get_ancestor_objects_with_scopes(
                    None, use_saved=True
                )
            ),
        )
        return resolved_config

    def compile_admitted_invocation(
        self,
        compilation: ZMQCompilationRequest,
        *,
        request_context: ZMQExecutionContext,
        admitted: object,
    ) -> CompiledInvocation:
        """Compile ``compilation`` into a ``CompiledInvocation`` for the admitted request."""
        del request_context, admitted
        return CompiledBundleInvocation(compilation.compile_bundle())

    def _execute_with_orchestrator(
        self,
        request_context: ZMQExecutionContext,
    ) -> Mapping[str, object]:
        auxiliary_params = request_context.auxiliary_params
        progress_context = request_context.progress_context()
        progress_emitter = ZMQProgressEmitter(
            enqueue=self._enqueue_progress,
            execution_id=request_context.execution_id,
            subject_id=request_context.subject_id,
        )

        partition_values: list[str] | None = None
        debug_execution_config = None
        compilation_resolved = False
        try:
            compile_artifact_id = request_context.request_payload.compile_artifact_id
            if compile_artifact_id is None:
                progress_emitter.compile_started(len(request_context.pipeline_steps))
            admitted = self.admit_execution_request(request_context)
            if request_context.execution_id in self.active_executions:
                self.active_executions[request_context.execution_id].set_extra(
                    "admitted_execution",
                    admitted,
                )
            environment = ZMQOrchestratorEnvironmentRequest(
                execution_id=request_context.execution_id,
                subject_id=request_context.subject_id,
                execution_subject_id=request_context.request_payload.execution_subject_id,
                selected_pipeline_path=request_context.request_payload.selected_pipeline_path,
                debug_execution_config=auxiliary_params.debug_execution_config,
            ).prepare()
            debug_execution_policy = environment.debug_execution_policy
            debug_execution_config = environment.debug_execution_config
            dataset_root = environment.dataset_root
            self._ensure_request_global_config_context(request_context)
            execution_bundle = (
                request_context.for_request_context_execute_with_orchestrator(self)
            )
            resolved_config = None
            if execution_bundle is None:
                resolved_config = self.resolve_execution_global_config(
                    request_context,
                    admitted,
                )
                orchestrator = self._initialize_fresh_orchestrator(
                    request_context.execution_id,
                    dataset_root,
                    request_context.pipeline_config,
                    resolved_config=resolved_config,
                    selected_pipeline_path=request_context.request_payload.selected_pipeline_path,
                )
            else:
                orchestrator = self._initialize_compiled_orchestrator(
                    request_context.execution_id,
                    dataset_root,
                    request_context.pipeline_config,
                    execution_bundle=execution_bundle,
                    selected_pipeline_path=request_context.request_payload.selected_pipeline_path,
                )
            self._raise_if_cancelled(request_context.execution_id, "initialization")
            explicit_partitions = auxiliary_params.explicit_partition_values()
            partition_values = (
                explicit_partitions
                if explicit_partitions is not None
                else self._default_partition_values_for_execution(
                    orchestrator,
                    debug_execution_policy,
                    execution_bundle=execution_bundle,
                )
            )
            if compile_artifact_id is None:
                progress_emitter.planned_init_started(
                    partition_values=partition_values,
                    step_names=[step.name for step in request_context.pipeline_steps],
                )
            compilation = self._resolve_compilation(
                request_context=request_context,
                orchestrator=orchestrator,
                partition_values=partition_values,
                debug_execution_config=debug_execution_config,
                debug_execution_policy=debug_execution_policy,
                progress_emitter=progress_emitter,
                resolved_config=resolved_config,
                admitted=admitted,
            )
            compilation_resolved = True
            self._record_compilation_outputs(request_context.execution_id, compilation)
            self._raise_if_cancelled(request_context.execution_id, "compilation")
            outcome = self._finish_compilation_or_execute(
                request_context=request_context,
                orchestrator=orchestrator,
                compilation=compilation,
                progress_context=progress_context,
                debug_execution_policy=debug_execution_policy,
            )
        except ExecutionCancelledError:
            raise
        except Exception as error:
            if (
                request_context.request_payload.requires_compilation
                and not compilation_resolved
            ):
                self._emit_compile_failure(
                    progress_emitter=progress_emitter,
                    partition_values=partition_values,
                    error=error,
                )
            raise
        finally:
            try:
                if debug_execution_config is not None:
                    debug_execution_config.replay_mode.cleanup_paused_worker(
                        debug_execution_config.debug_session_id
                    )
            finally:
                self._worker_assignments_by_execution.pop(
                    request_context.execution_id,
                    None,
                )
        return outcome()

    def _initialize_fresh_orchestrator(
        self,
        execution_id: str,
        dataset_root: str,
        pipeline_config,
        *,
        resolved_config: GlobalPipelineConfig,
        selected_pipeline_path: str | None = None,
    ):
        orchestrator = PipelineOrchestrator(
            dataset_root=Path(dataset_root),
            pipeline_config=pipeline_config,
            resolved_config=resolved_config,
            selected_pipeline_path=selected_pipeline_path,
            progress_callback=None,
            transport_config=self.config,
        )
        orchestrator.execution_id = execution_id
        orchestrator.initialize(resolved_config=resolved_config)
        self.active_executions[execution_id].set_extra("orchestrator", orchestrator)
        return orchestrator

    def _initialize_compiled_orchestrator(
        self,
        execution_id: str,
        dataset_root: str,
        pipeline_config,
        *,
        execution_bundle: CompiledExecutionBundle,
        selected_pipeline_path: str | None = None,
    ):
        orchestrator = PipelineOrchestrator.from_compiled_execution(
            execution_bundle,
            dataset_root=Path(dataset_root),
            pipeline_config=pipeline_config,
            selected_pipeline_path=selected_pipeline_path,
            transport_config=self.config,
        )
        orchestrator.execution_id = execution_id
        self.active_executions[execution_id].set_extra("orchestrator", orchestrator)
        return orchestrator

    def _raise_if_cancelled(self, execution_id: str, phase_name: str) -> None:
        if (
            self.active_executions[execution_id].status
            == ExecutionStatus.CANCELLED.value
        ):
            logger.info(
                "[%s] Execution cancelled after %s, aborting",
                execution_id,
                phase_name,
            )
            raise ExecutionCancelledError("Execution cancelled by user")

    @staticmethod
    def _default_partition_values_for_execution(
        orchestrator,
        debug_execution_policy,
        *,
        execution_bundle: CompiledExecutionBundle | None = None,
    ) -> list[str]:
        available_axis_ids = (
            execution_bundle.axis_ids
            if execution_bundle is not None
            else tuple(
                orchestrator.get_component_keys(
                    AxisFamily.active().partition_axis()
                )
            )
        )
        return debug_execution_policy.axis_filter_for_available(available_axis_ids)

    def _resolve_compilation(
        self,
        *,
        request_context: ZMQExecutionContext,
        orchestrator,
        partition_values: list[str],
        debug_execution_config,
        debug_execution_policy,
        progress_emitter: ZMQProgressEmitter,
        resolved_config: GlobalPipelineConfig | None,
        admitted: object = (),
    ):
        request_context.for_request_context_resolve_compilation(self)
        return request_context.create_compilation_request(ZMQCompilationRequest(
            execution_id=request_context.execution_id,
            subject_id=request_context.subject_id,
            pipeline_steps=request_context.pipeline_steps,
            orchestrator=orchestrator,
            resolved_config=resolved_config,
            partition_values=partition_values,
            compile_artifact_id=request_context.request_payload.compile_artifact_id,
            compilation_signature=request_context.request_payload.compilation_signature,
            debug_replay_signature=request_context.request_payload.debug_replay_signature,
            retain_compile_artifact=self._retain_compile_artifact(
                debug_execution_config
            ),
            compiled_artifacts=self._compiled_artifacts,
            progress_emitter=progress_emitter,
            compiler_progress_queue=ZMQCompilerProgressQueue(
                enqueue=self._enqueue_progress,
                subject_id=request_context.subject_id,
            ),
            debug_execution_policy=debug_execution_policy,
            invocation_compiler=partial(
                self.compile_admitted_invocation,
                request_context=request_context,
                admitted=admitted,
            ),
        )).resolve()

    @staticmethod
    def _retain_compile_artifact(debug_execution_config) -> bool:
        if debug_execution_config is None:
            return False
        return debug_execution_config.replay_mode.retains_compile_artifact

    def _record_compilation_outputs(self, execution_id: str, compilation) -> None:
        self._worker_assignments_by_execution[execution_id] = (
            compilation.worker_assignments
        )
        if compilation.output_dataset.is_present:
            self.active_executions[execution_id].set_extra(
                compilation.output_dataset.EXECUTION_RECORD_KEY,
                compilation.output_dataset,
            )

    def _finish_compilation_or_execute(
        self,
        *,
        request_context: ZMQExecutionContext,
        orchestrator,
        compilation,
        progress_context: ProgressExecutionContext,
        debug_execution_policy,
    ) -> Callable[[], Mapping[str, object]]:
        if request_context.request_payload.compile_only:
            return partial(
                self._store_compile_artifact,
                request_context=request_context,
                compilation=compilation,
            )
        execution_results = ZMQWorkerExecutionRequest(
            execution_id=request_context.execution_id,
            orchestrator=orchestrator,
            invocation=compilation.invocation,
            runtime_observation_mode=(
                request_context.auxiliary_params.runtime_observation_mode_for(
                    compilation.execution_bundle
                )
            ),
            progress_context=progress_context,
            debug_execution_policy=debug_execution_policy,
            active_execution_record=self.active_executions[
                request_context.execution_id
            ],
            forward_worker_progress=self._forward_worker_progress,
            prepared_worker_runner=self._prepared_worker_runner,
        ).execute()
        self._export_runtime_observation(
            request_context=request_context,
            compilation=compilation,
            execution_results=execution_results,
        )
        return partial(compilation.invocation.publish_result, execution_results)

    def _export_runtime_observation(
        self,
        *,
        request_context: ZMQExecutionContext,
        compilation,
        execution_results,
    ) -> None:
        export_path = request_context.auxiliary_params.runtime_observation_export_path
        if export_path is None:
            return

        execution_bundle = compilation.execution_bundle
        export = request_context.auxiliary_params.runtime_observation_export_scope.export(
            execution_bundle=execution_bundle,
            output_dataset_root=compilation.output_dataset.output_dataset_root,
            execution_results=execution_results,
            server_environment=self._server_environment,
            execution_id=request_context.execution_id,
        )
        export.write(export_path)
        self.active_executions[request_context.execution_id].set_extra(
            ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_PATH.value,
            str(export_path),
        )
        self.active_executions[request_context.execution_id].set_extra(
            ZMQAuxiliaryParamField.RUNTIME_OBSERVATION_EXPORT_SCOPE.value,
            request_context.auxiliary_params.runtime_observation_export_scope.name,
        )
        logger.info(
            "[%s] Exported runtime observation to %s",
            request_context.execution_id,
            export_path,
        )

    def _store_compile_artifact(
        self,
        *,
        request_context: ZMQExecutionContext,
        compilation,
    ):
        self._compiled_artifacts[request_context.execution_id] = (
            ZMQCompileArtifactRecord(
                execution_id=request_context.execution_id,
                subject_id=request_context.subject_id,
                compilation_signature=request_context.request_payload.compilation_signature,
                debug_replay_signature=request_context.request_payload.debug_replay_signature,
                compilation=compilation,
                configs=request_context.configs,
            )
        )
        logger.info(
            "[%s] Compilation-only request completed and artifact stored (artifact_id=%s sig=%s)",
            request_context.execution_id,
            request_context.execution_id,
            request_context.request_payload.compilation_signature[:12],
        )
        self._set_compile_status("compiled success")
        return compilation.execution_bundle.runtime_contexts

    def _emit_compile_failure(
        self,
        *,
        progress_emitter: ZMQProgressEmitter,
        partition_values: list[str] | None,
        error: Exception,
    ) -> None:
        progress_emitter.compile_failed(
            axis_ids=self._compile_failure_axis_ids(partition_values),
            error=str(error),
        )

    @staticmethod
    def _ensure_request_global_config_context(
        request_context: ZMQExecutionContext,
    ) -> None:
        set_global_config(
            GlobalPipelineConfig,
            request_context.configs.global_pipeline,
        )

    @staticmethod
    def _compile_failure_axis_ids(partition_values: list[str] | None) -> list[str]:
        return [] if partition_values is None else partition_values

    def _kill_worker_processes(self) -> int:
        """Worker cleanup (graceful cancellation + kill)."""
        return ZMQWorkerCleanup(self.active_executions).cancel_orchestrators()

    def _interrupt_execution(self, execution_id: str) -> int:
        """Cancel the targeted orchestrator before terminating its workers."""

        return ZMQWorkerCleanup(self.active_executions).cancel_execution(execution_id)
