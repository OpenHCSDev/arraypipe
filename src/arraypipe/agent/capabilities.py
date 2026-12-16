from __future__ import annotations

from typing import ClassVar, cast

from arraypipe.agent.capability_invocations import (
    AgentCapabilityRegistryRequestInvocation,
    AgentDataclassRequestServiceInvocation,
    AgentFunctionInvocation,
    AgentResourceFunctionInvocation,
    AgentServerHealthInvocation,
    HostedTransportCapabilityMixin,
    SessionOperationInvocation,
)
from arraypipe.agent.dto.viewer_window_requests import ViewerEndpointDiscoveryResult
from python_introspect import to_jsonable

from arraypipe.agent import (
    authoring_capabilities as authoring_capabilities,
    dataset_capabilities,
    function_catalog_capabilities as function_catalog_capabilities,
    knowledge_capabilities as knowledge_capabilities,
    runtime_server_capabilities as runtime_server_capabilities,
    ui_bridge_capabilities,
    viewer_capabilities,
)
from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentCapabilityRegistry,
    AgentCapabilitySearchRequest,
    AgentCapabilitySearchResult,
    AgentCapabilitySurfaceSelection,
    AgentServiceInvocation,
    CapabilityTransport,
    LocalCapabilitySurfaceProfile,
    ProgressAcknowledgedCapability,
    agent_capability_declarations,
)
from arraypipe.agent.capability_exposition import (
    AgentCapabilityExposition,
    AgentCapabilityGroup,
    CapabilityKind,
    CapabilityRole,
    CapabilityTargetContext,
    CapabilityVisibility,
    CapabilityWorkflowGroup,
    CapabilityWorkflowStage,
)
from arraypipe.agent.capability_transport import (
    ResourceName,
    ToolName,
    _load_capability_extensions,
)
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.mcp import McpServerHealthResult
from arraypipe.agent.dto.session import (
    DatasetListState,
    DatasetRequest,
    PipelineStepsState,
    SessionEventBatch,
    SessionEventsRequest,
    SessionEventSummary,
)
from arraypipe.agent.profile import AgentProfile
from arraypipe.application import Application, FromActiveApplication
from arraypipe.authoring.session.operations import HeadlessOperation, SessionOperation
from arraypipe.authoring.session.views import DatasetListView, PipelineStepsView
from arraypipe.agent.capability_declarations import (
    AgentFromFieldsServiceInvocation,
    MainThreadProgressCapability,
)
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileQueryResult,
    DatasetFileStreamRequest,
    DatasetFileStreamResult,
    DatasetImageSampleRequest,
    DatasetImageSampleResult,
    DatasetPathInspectionRequest,
    DatasetPathInspectionResult,
)
from arraypipe.agent.ui_connection import AgentConnectionRequestServiceInvocation


class DatasetPathCapability(AgentCapabilityDeclaration):
    """Capability that works from an explicit local dataset path."""

    service = "dataset_inspection"
    security_requirements = ("AgentPathPolicy readable root",)
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.DATASET_DATA,
        workflow_stage=CapabilityWorkflowStage.DATA_PREPARATION,
        target_context=CapabilityTargetContext.DATASET_PATH,
        visibility=CapabilityVisibility.BEGINNER,
    )

class InspectDatasetPathCapability(ProgressAcknowledgedCapability, DatasetPathCapability):
    wire_name = ToolName("inspect_dataset_path")
    cli_command = "inspect-dataset"
    title = "Inspect dataset path"
    description = (
        "Diagnostic-only, read-only inspection of a local dataset folder: source "
        "handler detection, dataset metadata, image-file samples, filename parse "
        "coverage, registry-derived format-specific candidate evidence, "
        "workspace-preparation advice, and structured workflow routing. "
        "It does not configure a running UI or make a handler override the setup "
        "route; use the dataset-manager code document plus selected-dataset init "
        "when the result must remain visible in the desktop. Dataset contents "
        "remain read-only."
    )
    mutating = True
    side_effects = (
        "may_prepare_source_reader_runtime",
        "may_write_runtime_bundle_cache",
    )
    data_exposure = (
        "local_dataset_path",
        "dataset_metadata",
        "image_file_names",
        "result_artifact_names",
        "filename_parse_summaries",
    )
    input_contract = DatasetPathInspectionRequest
    output_contract = DatasetPathInspectionResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.inspect(request),
    )

class QueryDatasetFilesCapability(MainThreadProgressCapability, DatasetPathCapability):
    wire_name = ToolName("query_dataset_files")
    cli_command = "query-dataset-files"
    title = "Query dataset files"
    description = (
        "Read-only query of image/result file records exposed "
        "by a local dataset inventory. Returns virtual image names, source "
        "paths, result artifact paths, and metadata from the same inventory "
        "API used by the Dataset Browser. For retained outputs outside the standard "
        "dataset layout, pass result_directory with kind='result'. This inspects "
        "persisted files and bounded native previews without handler detection "
        "or inferred acquisition identity; it does not attest writer success."
    )
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "result_artifact_names",
        "file_metadata",
    )
    input_contract = DatasetFileQueryRequest
    output_contract = DatasetFileQueryResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.query_files(request),
    )

class SampleDatasetImageCapability(MainThreadProgressCapability, DatasetPathCapability):
    wire_name = ToolName("sample_dataset_image")
    cli_command = "sample-dataset-image"
    title = "Sample dataset image"
    description = (
        "Resolves a dataset image by virtual/source path, full virtual path, "
        "or unique basename, then reads bounded pixels from a native-resolution "
        "region and returns its statistics scope, source/resolution shapes, selected "
        "resolution, and downsampling provenance. Omit resolution_index for safe "
        "automatic selection or pass 0 for exact full-resolution pixels."
    )
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "bounded_image_pixels",
    )
    input_contract = DatasetImageSampleRequest
    output_contract = DatasetImageSampleResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.sample_image(request),
    )

class StreamDatasetFilesToViewerCapability(
    MainThreadProgressCapability, DatasetPathCapability
):
    wire_name = ToolName("stream_dataset_files_to_viewer")
    cli_command = "stream-dataset-files"
    title = "Stream dataset files to viewer"
    description = (
        "Resolves image or ROI result records by virtual path, source path, "
        "result path, basename, or bounded inventory query, then streams them "
        "to a managed viewer through the same core service used by the Dataset Browser. "
        "Set result_directory to reopen retained native results independently of "
        "their output location; dataset_path supplies the original source context. "
        "ROI reopening requires persisted source metadata, not filename guesses."
    )
    service = "dataset_streaming"
    mutating = True
    side_effects = ("launches_or_updates_managed_viewer",)
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "result_artifact_names",
        "viewer_connection",
    )
    runtime_requirements = ("streaming_viewer_runtime",)
    required_extras = ("viz",)
    input_contract = DatasetFileStreamRequest
    output_contract = DatasetFileStreamResult
    invocation = AgentConnectionRequestServiceInvocation(
        service=lambda context: context.dataset_streaming_service,
        method=lambda service, request, connection: service.stream_files(
            request, ui_bridge_connection=connection
        ),
    )



class WorkflowGroupCapabilitySurfaceMixin(LocalCapabilitySurfaceProfile):
    """Restrict a surface to non-expert authoritative workflow-group declarations."""

    workflow_groups: ClassVar[frozenset[CapabilityWorkflowGroup]]

    def includes(self, capability: type[AgentCapabilityDeclaration]) -> bool:
        return (
            capability.exposition.workflow_group in self.workflow_groups
            and capability.exposition.visibility is not CapabilityVisibility.EXPERT
            and capability.exposition.role
            not in (CapabilityRole.EXPERT, CapabilityRole.FALLBACK)
            and super().includes(capability)
        )


class DesktopLocalCapabilitySurfaceProfile(WorkflowGroupCapabilitySurfaceMixin):
    name: ClassVar[str] = "desktop"
    title = "Desktop user surface"
    distribution_base_extras = ("gui", "mcp")
    workflow_groups = frozenset(
        (
            CapabilityWorkflowGroup.DISCOVERY,
            CapabilityWorkflowGroup.KNOWLEDGE,
            CapabilityWorkflowGroup.FUNCTION_AUTHORING,
            CapabilityWorkflowGroup.PIPELINE_AUTHORING,
            CapabilityWorkflowGroup.DATASET_DATA,
            CapabilityWorkflowGroup.UI_SELECTED_DATASET,
            CapabilityWorkflowGroup.HEADLESS_EXECUTION,
            CapabilityWorkflowGroup.UI_CONTROL,
            CapabilityWorkflowGroup.UI_STATE_EDITING,
            CapabilityWorkflowGroup.VIEWER_REVIEW,
        )
    )


class AuthoringLocalCapabilitySurfaceProfile(WorkflowGroupCapabilitySurfaceMixin):
    name: ClassVar[str] = "authoring"
    title = "Authoring surface"
    workflow_groups = frozenset(
        (
            CapabilityWorkflowGroup.DISCOVERY,
            CapabilityWorkflowGroup.KNOWLEDGE,
            CapabilityWorkflowGroup.FUNCTION_AUTHORING,
            CapabilityWorkflowGroup.PIPELINE_AUTHORING,
        )
    )


class CoreLocalCapabilitySurfaceProfile(WorkflowGroupCapabilitySurfaceMixin):
    name: ClassVar[str] = "core"
    title = "Core local workflow surface"
    workflow_groups = frozenset(
        (
            *AuthoringLocalCapabilitySurfaceProfile.workflow_groups,
            CapabilityWorkflowGroup.DATASET_DATA,
            CapabilityWorkflowGroup.HEADLESS_EXECUTION,
        )
    )

    def includes(self, capability: type[AgentCapabilityDeclaration]) -> bool:
        return not capability.runtime_requirements and super().includes(capability)


class DiscoveryCapability(AgentCapabilityDeclaration):
    """Capability exposed in the initial server/capability discovery lane."""

    service = "capability_registry"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.DISCOVERY,
        workflow_stage=CapabilityWorkflowStage.DISCOVERY,
        target_context=CapabilityTargetContext.SERVER,
        visibility=CapabilityVisibility.BEGINNER,
    )


class CapabilityRegistryDiscoveryCapability(
    HostedTransportCapabilityMixin,
    DiscoveryCapability,
):
    """Shared base for discovery capabilities returning the capability registry."""

    output_contract = AgentCapabilityRegistry

    @classmethod
    def project_mcp_transport_result(
        cls,
        result,
        selection: AgentCapabilitySurfaceSelection,
    ):
        del result
        return to_jsonable(
            get_capability_registry(selection.transport, selection.local_profile)
        )


class CapabilitiesResourceCapability(CapabilityRegistryDiscoveryCapability):
    wire_name = ResourceName("capabilities")
    title = FromActiveApplication(
        lambda application: f"{application.display_name} agent capability registry"
    )
    description = (
        "Lists the resources, tools, side effects, and extras exposed by this server."
    )
    invocation = AgentResourceFunctionInvocation(
        function=lambda: get_capability_registry(),
    )


class HealthCheckCapability(DiscoveryCapability):
    wire_name = ToolName("health_check")
    cli_command = "health"
    title = "Health check"
    description = FromActiveApplication(
        lambda application: (
            f"Reports {application.display_name} MCP health, installed {application.display_name} version, packaged-resource "
            "readiness, server process identity, source freshness, installation-generation "
            "freshness, and the client-owned reconnect contract for stale-process "
            "diagnostics."
        )
    )
    exposition = DiscoveryCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.DIAGNOSTIC,
        role=CapabilityRole.DIAGNOSTIC,
    )
    data_exposure = (
        "installed_application_version",
        "packaged_resource_readiness",
        "packaged_resource_paths",
        "mcp_process_identity",
        "mcp_source_freshness",
        "mcp_installation_generation",
    )
    output_contract = McpServerHealthResult
    invocation = AgentServerHealthInvocation()


class ListCapabilitiesCapability(CapabilityRegistryDiscoveryCapability):
    wire_name = ToolName("list_capabilities")
    title = "List capabilities"
    description = "Returns the canonical agent capability registry."
    invocation = AgentFunctionInvocation(
        function=lambda: get_capability_registry(),
    )


class SearchCapabilitiesCapability(
    HostedTransportCapabilityMixin,
    DiscoveryCapability,
):
    wire_name = ToolName("search_capabilities")
    title = "Search capabilities"
    description = (
        "Returns a bounded task-specific projection of the selected canonical "
        "capability registry. Filter by registry-owned workflow group, stage, target "
        "context, visibility, role, side effects, or free text before choosing tools."
    )
    input_contract = AgentCapabilitySearchRequest
    output_contract = AgentCapabilitySearchResult
    invocation = AgentCapabilityRegistryRequestInvocation(
        method=AgentCapabilityRegistry.search,
    )


class SessionCapability(AgentCapabilityDeclaration):
    """Capability served by the agent context's session."""

    service: ClassVar[str] = "session"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.HEADLESS_EXECUTION,
        workflow_stage=CapabilityWorkflowStage.EXECUTION,
        target_context=CapabilityTargetContext.HEADLESS_SESSION,
        visibility=CapabilityVisibility.STANDARD,
    )


class StatusSessionCapability(SessionCapability):
    """Session capability reporting read-only workflow status."""

    exposition = SessionCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.STATUS,
    )


def _session_operation_capability(
    operation: type[SessionOperation],
) -> type[SessionCapability]:
    """The MCP tool derived from one headless session operation."""

    return type(
        f"{operation.__name__}Capability",
        (SessionCapability,),
        {
            "__module__": __name__,
            "__doc__": operation.__doc__,
            "wire_name": ToolName(operation.operation_id),
            "title": operation.tooltip,
            "description": operation.description,
            "mutating": bool(operation.side_effects),
            "side_effects": operation.side_effects,
            "input_contract": operation.request,
            "output_contract": operation.result,
            "invocation": SessionOperationInvocation(operation),
        },
    )


SESSION_OPERATION_CAPABILITIES = tuple(
    _session_operation_capability(operation)
    for operation in SessionOperation.all()
    if issubclass(operation, HeadlessOperation)
)

_KERNEL_CAPABILITY_MODULES = (dataset_capabilities, ui_bridge_capabilities, viewer_capabilities)


class SessionDatasetsCapability(StatusSessionCapability):
    wire_name = ToolName("session_datasets")
    title = "Session datasets"
    description = (
        "Returns the session's dataset rows (initialized, compiled, pending, "
        "running, terminal status, progress) and the operations available for "
        "the current selection."
    )
    output_contract = DatasetListState
    invocation = AgentServiceInvocation(
        service=lambda context: context.session,
        method=lambda session: DatasetListView.state_of(session),
    )


class SessionPipelineCapability(StatusSessionCapability):
    wire_name = ToolName("session_pipeline")
    title = "Session dataset pipeline"
    description = "Returns one dataset's pipeline steps as the session holds them."
    input_contract = DatasetRequest
    output_contract = PipelineStepsState
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.session,
        method=lambda session, request: PipelineStepsView.state_of(
            session, request.scope_id
        ),
    )


class SessionEventsCapability(ProgressAcknowledgedCapability, StatusSessionCapability):
    wire_name = ToolName("session_events")
    title = "Session events"
    description = (
        "Returns the session events published after after_sequence, waiting up "
        "to timeout_seconds for the first one. Operations return the sequence "
        "they started at; pass it here instead of polling dataset state."
    )
    input_contract = SessionEventsRequest
    output_contract = SessionEventBatch
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.session,
        method=lambda session, request: SessionEventBatch(
            events=tuple(
                SessionEventSummary(
                    sequence=record.sequence,
                    kind=record.event.kind,
                    scope_id=record.event.scope_id,
                    message=record.event.message,
                )
                for record in session.event_log.after(
                    request.after_sequence,
                    timeout_seconds=request.timeout_seconds,
                )
            ),
            last_sequence=session.event_log.last_sequence,
        ),
    )


class SweepViewerEndpointsCapability(DiscoveryCapability):
    wire_name = ToolName("sweep_viewer_endpoints")
    cli_command = "viewer-endpoints"
    title = "Sweep viewer endpoints"
    description = FromActiveApplication(
        lambda application: (
            f"Sweeps the local {application.display_name} IPC directory for live viewer "
            "endpoints, probes each through the viewer-window state authority, and "
            "classifies every live viewer as owned or foreign relative to this process. "
            "Dead sockets are filtered by a bind probe; non-viewer endpoint pairs "
            "(execution, UI bridge) are excluded."
        )
    )
    service = "viewer_endpoint_discovery"
    exposition = DiscoveryCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.DIAGNOSTIC,
        role=CapabilityRole.DIAGNOSTIC,
    )
    data_exposure = ("viewer_endpoint_inventory",)
    output_contract = ViewerEndpointDiscoveryResult
    invocation = AgentServiceInvocation(
        service=lambda context: context.viewer_endpoint_discovery_service,
        method=lambda service: service.sweep(),
    )


def _capability_groups(
    capabilities: tuple[type[AgentCapabilityDeclaration], ...],
) -> tuple[AgentCapabilityGroup, ...]:
    groups: list[AgentCapabilityGroup] = []
    for workflow_group in CapabilityWorkflowGroup:
        grouped_capabilities = tuple(
            capability
            for capability in capabilities
            if capability.exposition.workflow_group is workflow_group
        )
        if not grouped_capabilities:
            continue
        groups.append(
            AgentCapabilityGroup(
                workflow_group=workflow_group,
                capability_names=tuple(
                    name
                    for capability in grouped_capabilities
                    if (name := capability.name) is not None
                ),
                tool_count=sum(
                    1
                    for capability in grouped_capabilities
                    if capability.kind is CapabilityKind.TOOL
                ),
                resource_count=sum(
                    1
                    for capability in grouped_capabilities
                    if capability.kind is CapabilityKind.RESOURCE
                ),
            )
        )
    return tuple(groups)


def get_capability_registry(
    capability_transport: CapabilityTransport | None = None,
    capability_surface_profile: LocalCapabilitySurfaceProfile | None = None,
) -> AgentCapabilityRegistry:
    """Return the canonical registry projected through transport and visibility."""
    # The active profile imports the application's own capability declarations.
    AgentProfile.active()
    capabilities = agent_capability_declarations()
    selection = AgentCapabilitySurfaceSelection.for_surface(
        transport=capability_transport,
        local_profile=capability_surface_profile,
    )
    selected_capabilities = tuple(
        capability for capability in capabilities if selection.includes(capability)
    )
    return AgentCapabilityRegistry(
        schema_version=SCHEMA_VERSION,
        capabilities=selected_capabilities,
        groups=_capability_groups(selected_capabilities),
        surface_profile=selection.local_profile.name,
    )


def get_agent_capability(name: str) -> type[AgentCapabilityDeclaration]:
    """Return the declaration that owns one final MCP/resource ABI name."""
    AgentProfile.active()
    _load_capability_extensions()
    for declaration in AgentCapabilityDeclaration.__registry__.values():
        if declaration.name == name:
            return declaration
    raise KeyError(
        f"Unknown {cast(type[Application], Application.active()).display_name} agent capability: {name}"
    )
