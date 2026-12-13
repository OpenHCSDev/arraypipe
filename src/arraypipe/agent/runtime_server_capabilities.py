from __future__ import annotations

from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentFromFieldsServiceInvocation,
)
from arraypipe.agent.capability_exposition import (
    AgentCapabilityExposition,
    CapabilityRole,
    CapabilityTargetContext,
    CapabilityVisibility,
    CapabilityWorkflowGroup,
    CapabilityWorkflowStage,
)
from arraypipe.agent.capability_invocations import AgentDataclassRequestServiceInvocation
from arraypipe.agent.capability_transport import ToolName
from arraypipe.agent.dto.execution import (
    RuntimeBootstrapStartRequest,
    RuntimeDebugArtifactExportRequest,
    RuntimeDebugArtifactExportResult,
    RuntimeDebugCommandRequest,
    RuntimeDebugCommandResult,
    RuntimeDebugInspectionRequest,
    RuntimeDebugInspectionResult,
    RuntimeServerExecutionStatusRequest,
    RuntimeServerInfoRequest,
)
from arraypipe.agent.dto.runtime_bootstrap_dto import (
    RuntimeBootstrapCloseRequest,
    RuntimeBootstrapCloseResult,
    RuntimeBootstrapObserveRequest,
    RuntimeBootstrapState,
    RuntimeServerInfo,
    RuntimeServerScanRequest,
    RuntimeServerScanResult,
)
from arraypipe.agent.dto.runtime_execution_status_dto import RuntimeExecutionStatus
from arraypipe.application import FromActiveApplication


class RuntimeServerCapability(AgentCapabilityDeclaration):
    """Capability that targets a running runtime server."""

    service = "runtime_server"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.RUNTIME_DIAGNOSTICS,
        workflow_stage=CapabilityWorkflowStage.DIAGNOSTIC,
        target_context=CapabilityTargetContext.RUNTIME_SERVER,
        visibility=CapabilityVisibility.EXPERT,
        role=CapabilityRole.DIAGNOSTIC,
    )


class StartOwnedRuntimeCapability(RuntimeServerCapability):
    wire_name = ToolName("start_owned_runtime")
    cli_command = "runtime-start-owned"
    title = "Start owned execution runtime"
    description = "Explicitly spawn once at an empty local execution pair after native write admission. Returns the exact child handle promptly, without catalogue warming or adopting/replacing any endpoint. Never replay an uncertain startup."
    mutating = True
    side_effects = ("spawns_owned_execution_runtime", "writes_native_startup_artifacts")
    exposition = RuntimeServerCapability.exposition.refine(
        workflow_group=CapabilityWorkflowGroup.FUNCTION_AUTHORING,
        visibility=CapabilityVisibility.STANDARD,
        role=CapabilityRole.PRIMARY,
        workflow_stage=CapabilityWorkflowStage.CONTROL,
    )
    input_contract = RuntimeBootstrapStartRequest
    output_contract = RuntimeBootstrapState
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.start_from_request(request),
    )


class ObserveOwnedRuntimeCapability(RuntimeServerCapability):
    wire_name = ToolName("observe_owned_runtime")
    title = "Observe owned runtime startup"
    description = "Read startup activity and readiness of the exact spawned child handle. No spawn, replacement, catalogue warming, or mutation. Preserve pending/uncertain handles."
    input_contract = RuntimeBootstrapObserveRequest
    output_contract = RuntimeBootstrapState
    exposition = StartOwnedRuntimeCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.STATUS
    )
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.observe_bootstrap(request),
    )


class CloseOwnedRuntimeCapability(RuntimeServerCapability):
    wire_name = ToolName("close_owned_runtime")
    title = "Close exact owned execution runtime"
    description = "Close only the retained bootstrap child proven by both native endpoint reservations. FORCE sends at most one shutdown request and closes through the exact process owner within the existing budget; listener disappearance is not process exit. GRACEFUL clears workers but keeps the server. Retain unresolved handles and observe without replay."
    mutating = True
    side_effects = ("requests_owned_runtime_shutdown", "terminates_exact_owned_process")
    exposition = StartOwnedRuntimeCapability.exposition
    input_contract = RuntimeBootstrapCloseRequest
    output_contract = RuntimeBootstrapCloseResult
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.close_bootstrap(request),
    )


class ScanRuntimeServersCapability(RuntimeServerCapability):
    wire_name = ToolName("scan_runtime_servers")
    cli_command = "runtime-scan"
    title = "Scan runtime servers"
    description = FromActiveApplication(
        lambda application: (
            f"Scans candidate ports for running {application.display_name} ZMQ execution servers."
        )
    )
    input_contract = RuntimeServerScanRequest
    output_contract = RuntimeServerScanResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.scan_from_request(request),
    )


class GetRuntimeServerInfoCapability(RuntimeServerCapability):
    wire_name = ToolName("get_runtime_server_info")
    cli_command = "runtime-info"
    title = "Get runtime server info"
    description = FromActiveApplication(
        lambda application: (
            f"Returns a read-only server snapshot from a running {application.display_name} ZMQ execution server."
        )
    )
    input_contract = RuntimeServerInfoRequest
    output_contract = RuntimeServerInfo
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.server_info_from_request(request),
    )


class GetRuntimeServerExecutionStatusCapability(RuntimeServerCapability):
    wire_name = ToolName("get_runtime_server_execution_status")
    cli_command = "runtime-status"
    title = "Get runtime execution status"
    description = FromActiveApplication(
        lambda application: (
            f"Returns a bounded execution-status projection from a running {application.display_name} runtime server."
        )
    )
    input_contract = RuntimeServerExecutionStatusRequest
    output_contract = RuntimeExecutionStatus
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.execution_status_from_request(request),
    )


_PAUSED_DEBUG_RUNTIME_REQUIREMENTS = FromActiveApplication(
    lambda application: (
        f"running_{application.name}_execution_server",
        "paused_debug_session",
    )
)


class InspectDebugRuntimeValuesCapability(RuntimeServerCapability):
    wire_name = ToolName("inspect_debug_runtime_values")
    cli_command = "runtime-debug-values"
    title = "Inspect paused runtime values"
    description = FromActiveApplication(
        lambda application: (
            "Returns the renderer-independent artifact keys, storage locations, and "
            f"value types visible in one paused {application.display_name} debug worker."
        )
    )
    runtime_requirements = _PAUSED_DEBUG_RUNTIME_REQUIREMENTS
    data_exposure = (
        "runtime_artifact_keys",
        "runtime_artifact_storage_locations",
        "runtime_value_types",
    )
    input_contract = RuntimeDebugInspectionRequest
    output_contract = RuntimeDebugInspectionResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.runtime_debug_inspection_from_request(
            request
        ),
    )


class ServiceMutatingMixin(RuntimeServerCapability):
    """Shared mutating and runtime_requirements declarations."""

    mutating = True
    runtime_requirements = _PAUSED_DEBUG_RUNTIME_REQUIREMENTS


class SendDebugCommandCapability(ServiceMutatingMixin):
    wire_name = ToolName("send_debug_command")
    cli_command = "runtime-debug-command"
    title = "Send debug worker command"
    description = FromActiveApplication(
        lambda application: (
            "Sends one DebugWorkerCommandRequest command type (toggle, step, run, "
            "run_to_pause, restart, choose_source_group, random_source_group, stop) "
            f"to a paused {application.display_name} debug worker and returns the resulting worker "
            "status. Fails closed against the DebugCommandType authority."
        )
    )
    side_effects = ("mutates_debug_worker_state",)
    data_exposure = ("runtime_debug_worker_status",)
    input_contract = RuntimeDebugCommandRequest
    output_contract = RuntimeDebugCommandResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.debug_command_from_request(request),
    )


class ExportDebugArtifactCapability(ServiceMutatingMixin):
    wire_name = ToolName("export_debug_artifact")
    cli_command = "runtime-debug-export"
    title = "Export debug artifact"
    description = (
        "Requests server-side export/materialization of one artifact ref "
        "reported by runtime-debug-values into a writable agent root, and "
        "returns the exported reference. The export root is validated against "
        "the agent path-policy writable roots before the request is issued."
    )
    side_effects = ("writes_debug_artifact_export",)
    data_exposure = ("runtime_artifact_export",)
    input_contract = RuntimeDebugArtifactExportRequest
    output_contract = RuntimeDebugArtifactExportResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.runtime_server_service,
        method=lambda service, request: service.debug_artifact_export_from_request(
            request
        ),
    )
