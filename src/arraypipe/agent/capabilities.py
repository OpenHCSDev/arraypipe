from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import getdoc
from typing import ClassVar, cast

from python_introspect import to_jsonable

from arraypipe.agent import ui_bridge_capabilities, viewer_capabilities
from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentCapabilityInvocation,
    AgentCapabilityRegistry,
    AgentCapabilitySearchRequest,
    AgentCapabilitySearchResult,
    AgentCapabilitySurfaceSelection,
    AgentDataclassInputMixin,
    AgentFromFieldsInputMixin,
    AgentServiceInvocation,
    CapabilityMcpBinder,
    CapabilityTransport,
    FullLocalCapabilitySurfaceProfile,
    LocalCapabilitySurfaceProfile,
    MainThreadProgressCapability,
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
    SYMBOL_ID_INPUT,
    TOPIC_ID_INPUT,
    AgentConfigPatchInputMixin,
    AgentScalarInputContract,
    ResourceName,
    ToolName,
    _keyword_parameter,
    _load_capability_extensions,
)
from arraypipe.agent.dto.architecture import (
    ArchitectureTopic,
    ArchitectureTopicPage,
    InternalApiSymbol,
)
from arraypipe.agent.dto.authoring import (
    AuthoringContext,
    AuthoringContextRequest,
)
from arraypipe.agent.dto.common import SCHEMA_VERSION, RenderedSource
from arraypipe.agent.dto.config import (
    ConfigPatch,
    ConfigRef,
    ConfigSchema,
    ConfigSchemaRequest,
    ConfigSourceRenderRequest,
    ConfigValidationResult,
)
from arraypipe.agent.dto.custom_function_registration_dto import (
    CustomFunctionRegistrationHandle,
    CustomFunctionRegistrationObservation,
    CustomFunctionRegistrationRequest,
    CustomFunctionRegistrationResult,
)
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
from arraypipe.agent.dto.execution_artifact_plan_dto import (
    ArtifactPlanInspection,
    PipelineSourceArtifactPlanInspectionRequest,
    SourceWorkspaceSummary,
)
from arraypipe.agent.dto.functions import (
    FunctionCatalogPage,
    FunctionCatalogPreparationHandle,
    FunctionCatalogPreparationState,
    FunctionDetail,
    FunctionDetailRequest,
    FunctionSearchRequest,
)
from arraypipe.agent.dto.knowledge import (
    KnowledgeBaseCatalog,
    KnowledgeBaseDocument,
    KnowledgeBaseDocumentRequest,
    KnowledgeBaseSearchRequest,
    KnowledgeBaseSearchResult,
)
from arraypipe.agent.dto.mcp import McpServerHealthResult
from arraypipe.agent.dto.pipeline import (
    CreatePipelineRequest,
    FunctionStepAddRequest,
    PipelineRef,
    PipelineSourceRenderRequest,
    PipelineSpec,
    PipelineValidationRequest,
    PipelineValidationResult,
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
from arraypipe.agent.dto.session import (
    DatasetListState,
    DatasetRequest,
    PipelineStepsState,
    SessionEventBatch,
    SessionEventsRequest,
    SessionEventSummary,
)
from arraypipe.agent.dto.viewer import ViewerEndpointDiscoveryResult
from arraypipe.agent.profile import AgentProfile
from arraypipe.application import Application, FromActiveApplication
from arraypipe.authoring.session.operations import HeadlessOperation, SessionOperation
from arraypipe.authoring.session.views import DatasetListView, PipelineStepsView


class NonExpertCapabilitySurfaceMixin(LocalCapabilitySurfaceProfile):
    """Exclude declarations intentionally marked expert-only or fallback."""

    def includes(self, capability: type[AgentCapabilityDeclaration]) -> bool:
        return (
            capability.exposition.visibility is not CapabilityVisibility.EXPERT
            and capability.exposition.role
            not in (CapabilityRole.EXPERT, CapabilityRole.FALLBACK)
            and super().includes(capability)
        )


class WorkflowGroupCapabilitySurfaceMixin(NonExpertCapabilitySurfaceMixin):
    """Restrict a surface to authoritative workflow-group declarations."""

    workflow_groups: ClassVar[frozenset[CapabilityWorkflowGroup]]

    def includes(self, capability: type[AgentCapabilityDeclaration]) -> bool:
        return (
            capability.exposition.workflow_group in self.workflow_groups
            and super().includes(capability)
        )


class SelfContainedCapabilitySurfaceMixin(LocalCapabilitySurfaceProfile):
    """Exclude capabilities requiring a separately running external runtime."""

    def includes(self, capability: type[AgentCapabilityDeclaration]) -> bool:
        return not capability.runtime_requirements and super().includes(capability)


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


class CoreLocalCapabilitySurfaceProfile(
    SelfContainedCapabilitySurfaceMixin,
    WorkflowGroupCapabilitySurfaceMixin,
):
    name: ClassVar[str] = "core"
    title = "Core local workflow surface"
    workflow_groups = frozenset(
        (
            *AuthoringLocalCapabilitySurfaceProfile.workflow_groups,
            CapabilityWorkflowGroup.DATASET_DATA,
            CapabilityWorkflowGroup.HEADLESS_EXECUTION,
        )
    )


@dataclass(frozen=True, slots=True)
class AgentFunctionInvocation(AgentCapabilityInvocation):
    """Execute a context-free function."""

    function: Callable[..., object]

    def execute(self, context: object, *arguments: object) -> object:
        del context
        return self.function(*arguments)


class AgentServerHealthInvocation(AgentCapabilityInvocation):
    """Process health owned by the serving transport; answers while stale."""

    __slots__ = ()

    allow_stale_server = True

    def execute(self, context: CapabilityMcpBinder, *arguments: object) -> object:
        del arguments
        return context.server_health()

    def execution_context(self, binder: CapabilityMcpBinder) -> CapabilityMcpBinder:
        return binder


class AgentResourceInvocationMixin(AgentCapabilityInvocation):
    """A no-argument read registered as an MCP resource instead of a tool."""

    __slots__ = ()

    kind: ClassVar[CapabilityKind] = CapabilityKind.RESOURCE

    def bind_mcp(
        self,
        declaration: type[AgentCapabilityDeclaration],
        binder: CapabilityMcpBinder,
    ) -> None:
        binder.register_resource(declaration, self)


class AgentResourceFunctionInvocation(
    AgentResourceInvocationMixin,
    AgentFunctionInvocation,
):
    __slots__ = ()


class AgentResourceServiceInvocation(
    AgentResourceInvocationMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


class AgentScalarInputMixin(AgentCapabilityInvocation):
    """One string declared by the capability's ``AgentScalarInputContract``."""

    __slots__ = ()

    @staticmethod
    def scalar_contract(
        declaration: type[AgentCapabilityDeclaration],
    ) -> AgentScalarInputContract:
        contract = declaration.input_contract
        if not isinstance(contract, AgentScalarInputContract):
            raise TypeError(
                f"{declaration.__name__} requires AgentScalarInputContract, "
                f"got {contract!r}."
            )
        return contract

    def tool_parameters(self, declaration, binder):
        contract = self.scalar_contract(declaration)
        return (
            _keyword_parameter(
                contract.field_name,
                str,
                (contract.for_contract_tool_parameters()),
            ),
            *super().tool_parameters(declaration, binder),
        )

    def call_arguments(self, declaration, binder, arguments):
        return (
            arguments[self.scalar_contract(declaration).field_name],
            *super().call_arguments(declaration, binder, arguments),
        )

    def configure_cli(self, declaration, parser, cli):
        contract = self.scalar_contract(declaration)
        contract.for_contract_configure_cli(parser)
        super().configure_cli(declaration, parser, cli)

    def cli_tool_arguments(self, declaration, args, cli):
        field_name = self.scalar_contract(declaration).field_name
        return {
            field_name: vars(args)[field_name],
            **super().cli_tool_arguments(declaration, args, cli),
        }


class AgentScalarServiceInvocation(AgentScalarInputMixin, AgentServiceInvocation):
    __slots__ = ()


class AgentFromFieldsServiceInvocation(
    AgentFromFieldsInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


class AgentDataclassRequestServiceInvocation(
    AgentDataclassInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


class AgentConfigPatchServiceInvocation(
    AgentConfigPatchInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class AgentCapabilityRegistryRequestInvocation(
    AgentDataclassInputMixin,
    AgentCapabilityInvocation,
):
    """Typed query whose execution context is the surface-selected registry."""

    method: Callable[..., object]

    def execute(self, context: object, *arguments: object) -> object:
        return self.method(context, *arguments)

    def execution_context(self, binder: CapabilityMcpBinder) -> object:
        return binder.selected_registry


class HostedTransportCapabilityMixin:
    """Nominal opt-in for capabilities audited as safe on a hosted server."""

    transport_availability: ClassVar[tuple[CapabilityTransport, ...]] = (
        CapabilityTransport.LOCAL_STDIO,
        CapabilityTransport.HOSTED_STREAMABLE_HTTP,
    )


class DiscoveryCapability(AgentCapabilityDeclaration):
    """Capability exposed in the initial server/capability discovery lane."""

    service = "capability_registry"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.DISCOVERY,
        workflow_stage=CapabilityWorkflowStage.DISCOVERY,
        target_context=CapabilityTargetContext.SERVER,
        visibility=CapabilityVisibility.BEGINNER,
    )


class KnowledgeCapability(AgentCapabilityDeclaration):
    """Capability that exposes bounded documentation or authoring context."""

    service = "knowledge_base"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.KNOWLEDGE,
        workflow_stage=CapabilityWorkflowStage.CONTEXT,
        target_context=CapabilityTargetContext.KNOWLEDGE_BASE,
        visibility=CapabilityVisibility.BEGINNER,
    )


class FunctionCatalogCapability(ProgressAcknowledgedCapability):
    """Capability that reads or extends the processing-function catalog."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.FUNCTION_AUTHORING,
        workflow_stage=CapabilityWorkflowStage.AUTHORING,
        target_context=CapabilityTargetContext.FUNCTION_REGISTRY,
        visibility=CapabilityVisibility.BEGINNER,
    )


class ConfigDraftCapability(AgentCapabilityDeclaration):
    """Capability that works with typed configuration draft state."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.PIPELINE_AUTHORING,
        workflow_stage=CapabilityWorkflowStage.AUTHORING,
        target_context=CapabilityTargetContext.CONFIG_DRAFT,
        visibility=CapabilityVisibility.STANDARD,
    )
    service = "config"


class PipelineDraftCapability(AgentCapabilityDeclaration):
    """Capability that works with pipeline draft or source planning state."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.PIPELINE_AUTHORING,
        workflow_stage=CapabilityWorkflowStage.AUTHORING,
        target_context=CapabilityTargetContext.PIPELINE_DRAFT,
        visibility=CapabilityVisibility.STANDARD,
    )


class HeadlessExecutionCapability(AgentCapabilityDeclaration):
    """Capability that works with headless execution sessions or jobs."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.HEADLESS_EXECUTION,
        workflow_stage=CapabilityWorkflowStage.EXECUTION,
        target_context=CapabilityTargetContext.HEADLESS_SESSION,
        visibility=CapabilityVisibility.STANDARD,
    )


class RuntimeServerCapability(AgentCapabilityDeclaration):
    """Capability that targets a running runtime server."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.RUNTIME_DIAGNOSTICS,
        workflow_stage=CapabilityWorkflowStage.DIAGNOSTIC,
        target_context=CapabilityTargetContext.RUNTIME_SERVER,
        visibility=CapabilityVisibility.EXPERT,
        role=CapabilityRole.DIAGNOSTIC,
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


class SearchFunctionsCapability(
    HostedTransportCapabilityMixin,
    FunctionCatalogCapability,
):
    wire_name = ToolName("search_functions")
    cli_command = "functions"
    title = "Search processing functions"
    description = FromActiveApplication(
        lambda application: (
            f"Searches the {application.display_name} function registry by name, module, library, tag, "
            "or doc text. The library selector accepts either the registry library "
            "or an exact declaration-owned backend tag."
        )
    )
    service = "function_catalog"
    input_contract = FunctionSearchRequest
    output_contract = FunctionCatalogPage
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.function_catalog,
        method=lambda service, request: service.search(
            query=request.query,
            library=request.library,
            limit=request.limit,
            compact_signatures=request.compact_signatures,
        ),
    )


class DescribeFunctionCapability(
    HostedTransportCapabilityMixin,
    FunctionCatalogCapability,
):
    wire_name = ToolName("describe_function")
    cli_command = "function"
    title = "Describe processing function"
    description = (
        "Returns signature, parameter, and bounded documentation details "
        "for one registry function."
    )
    service = "function_catalog"
    input_contract = FunctionDetailRequest
    output_contract = FunctionDetail
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.function_catalog,
        method=lambda service, request: service.get(
            request.function_id,
            max_doc_chars=request.max_doc_chars,
            compact_signature=request.compact_signature,
        ),
    )


class StartFunctionCatalogPreparationCapability(FunctionCatalogCapability):
    from arraypipe.agent.dto.execution_connection import ExecutionConnectionSpec

    wire_name = ToolName("start_function_catalog_preparation")
    cli_command = "start-function-catalog-preparation"
    title = "Start catalog preparation"
    description = "Starts/coalesces existing native catalog/kernel preparation at an explicit owned port. Returns promptly with the exact process-incarnation handle; no custom source is submitted. Observe status, then register only once ready."
    service = "endpoint_function_catalog"
    mutating = True
    side_effects = ("prepares_function_catalog", "writes_declared_kernel_caches")
    input_contract = ExecutionConnectionSpec
    output_contract = FunctionCatalogPreparationState
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.start_catalog_preparation(request),
    )


class GetFunctionCatalogPreparationStatusCapability(FunctionCatalogCapability):
    wire_name = ToolName("get_function_catalog_preparation_status")
    cli_command = "get-function-catalog-preparation-status"
    title = "Observe catalog preparation"
    description = "Returns the existing preparation future's current state/progress promptly. Use the exact returned connection/process handle; stale owners reject without starting or replacing a runtime."
    service = "endpoint_function_catalog"
    input_contract = FunctionCatalogPreparationHandle
    output_contract = FunctionCatalogPreparationState
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.catalog_preparation_status(request),
    )


class CancelFunctionCatalogPreparationCapability(FunctionCatalogCapability):
    wire_name = ToolName("cancel_function_catalog_preparation")
    cli_command = "cancel-function-catalog-preparation"
    title = "Cancel owned catalog preparation"
    description = "Signals cancellation of the same incarnation-bound preparation future without blocking for child cleanup. Observe status until terminal; it does not restart preparation or submit custom source."
    service = "endpoint_function_catalog"
    mutating = True
    side_effects = ("cancels_function_catalog_preparation",)
    input_contract = FunctionCatalogPreparationHandle
    output_contract = FunctionCatalogPreparationState
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.cancel_catalog_preparation(request),
    )


class RegisterCustomFunctionCapability(FunctionCatalogCapability):
    wire_name = ToolName("register_custom_function")
    cli_command = "register-custom-function"
    title = "Register custom function"
    description = (
        "Validates, registers, and optionally persists custom function Python "
        "source through CustomFunctionManager, then returns registry function_id "
        "values for MCP pipeline authoring. Requires an explicit execution port; "
        "persist=true also requires the endpoint's exact storage_dir and function_name "
        "under AgentPathPolicy writable roots before dispatch. Start/observe the native "
        "catalog preparation handle first; not-ready registration rejects before source dispatch. A transport timeout "
        "is uncertain, not proof that no source or registry mutation occurred."
    )
    service = "function_catalog"
    exposition = FunctionCatalogCapability.exposition.refine(
        visibility=CapabilityVisibility.STANDARD,
    )
    mutating = True
    side_effects = ("writes_custom_function_file", "updates_function_registry")
    input_contract = CustomFunctionRegistrationRequest
    output_contract = CustomFunctionRegistrationResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.function_catalog,
        method=lambda service, request: service.register_custom_function(request),
    )


class ObserveCustomFunctionRegistrationCapability(FunctionCatalogCapability):
    wire_name = ToolName("get_custom_function_registration_status")
    cli_command = "get-custom-function-registration-status"
    title = "Observe custom registration source"
    description = "Read exact publication/persistence proofs through the original native owners using observation_handle. Does not evaluate/load source or prepare a catalog. Missing evidence stays not_observed; it never authorizes registration replay or proves original mutation did not occur."
    service = "function_catalog"
    exposition = FunctionCatalogCapability.exposition.refine(
        visibility=CapabilityVisibility.STANDARD,
    )
    input_contract = CustomFunctionRegistrationHandle
    output_contract = CustomFunctionRegistrationObservation
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.function_catalog,
        method=lambda service, request: service.observe_custom_function_registration(
            request
        ),
    )


class KnowledgeResourceCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    wire_name = ResourceName("knowledge")
    title = FromActiveApplication(
        lambda application: f"{application.display_name} agent knowledge base"
    )
    description = FromActiveApplication(
        lambda application: (
            f"Lists source-backed {application.display_name} documentation available to agents."
        )
    )
    data_exposure = ("local_documentation_paths",)
    output_contract = KnowledgeBaseCatalog
    invocation = AgentResourceServiceInvocation(
        service=lambda context: context.knowledge_base_service,
        method=lambda service: service.list_documents(),
    )


class ListKnowledgeDocumentsCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    wire_name = ToolName("list_knowledge_documents")
    cli_command = "knowledge"
    title = "List knowledge documents"
    description = FromActiveApplication(
        lambda application: (
            f"Lists source-backed {application.display_name} documentation available through the MCP knowledge base."
        )
    )
    data_exposure = ("local_documentation_paths",)
    output_contract = KnowledgeBaseCatalog
    invocation = AgentServiceInvocation(
        service=lambda context: context.knowledge_base_service,
        method=lambda service: service.list_documents(),
    )


class GetKnowledgeDocumentCapability(
    MainThreadProgressCapability,
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    wire_name = ToolName("get_knowledge_document")
    cli_command = "knowledge-document"
    title = "Get knowledge document"
    description = FromActiveApplication(
        lambda application: (
            f"Returns one bounded allowlisted {application.display_name} documentation document or section."
        )
    )
    data_exposure = ("local_documentation_paths", "documentation_content")
    input_contract = KnowledgeBaseDocumentRequest
    output_contract = KnowledgeBaseDocument
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.knowledge_base_service,
        method=lambda service, request: service.get_document(request),
    )


class SearchKnowledgeCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    wire_name = ToolName("search_knowledge")
    cli_command = "knowledge-search"
    title = "Search knowledge base"
    description = FromActiveApplication(
        lambda application: (
            f"Searches the allowlisted {application.display_name} documentation knowledge base."
        )
    )
    data_exposure = ("local_documentation_paths", "documentation_content_snippets")
    input_contract = KnowledgeBaseSearchRequest
    output_contract = KnowledgeBaseSearchResult
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.knowledge_base_service,
        method=lambda service, request: service.search(request),
    )


class DescribeConfigSchemaCapability(
    HostedTransportCapabilityMixin,
    ConfigDraftCapability,
):
    wire_name = ToolName("describe_config_schema")
    cli_command = "config-schema"
    title = "Describe configuration schema"
    description = (
        "Reflects GlobalPipelineConfig, PipelineConfig, the FunctionStep config "
        "override surface, or read-only UIConfig without materializing lazy values. "
        "With no path_prefix it returns the top-level owner-derived map; pass a "
        "returned nested_schema_path to retrieve that subtree. Field path is for "
        "schema navigation; authoring_value_path gives the exact nested JSON "
        "object/list route accepted by the owning mutation boundary. Use "
        "config_type='step' for exact "
        "FunctionStepAddRequest.step_config_overrides structure. UIConfig fields "
        "are authored through the live UI ObjectState, not ConfigPatch."
    )
    input_contract = ConfigSchemaRequest
    output_contract = ConfigSchema
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.config_service,
        method=lambda service, request: service.describe_schema_request(request),
    )


class CreateConfigCapability(ConfigDraftCapability):
    wire_name = ToolName("create_config")
    title = "Create configuration"
    description = "Creates a draft config reference from a typed config patch."
    mutating = True
    side_effects = ("creates_in_memory_config_ref",)
    input_contract = ConfigPatch
    output_contract = ConfigRef
    invocation = AgentConfigPatchServiceInvocation(
        service=lambda context: context.config_service,
        method=lambda service, request: service.create(
            request.config_type,
            request,
        ),
    )


class ValidateConfigPatchCapability(ConfigDraftCapability):
    wire_name = ToolName("validate_config_patch")
    title = "Validate configuration patch"
    description = FromActiveApplication(
        lambda application: (
            f"Validates that a config patch can instantiate the target {application.display_name} config class."
        )
    )
    exposition = ConfigDraftCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.VALIDATION,
    )
    input_contract = ConfigPatch
    output_contract = ConfigValidationResult
    invocation = AgentConfigPatchServiceInvocation(
        service=lambda context: context.config_service,
        method=lambda service, request: service.validate_patch(
            request.config_type,
            request,
        ),
    )


class RenderConfigSourceCapability(ConfigDraftCapability):
    wire_name = ToolName("render_config_source")
    title = "Render configuration source"
    description = FromActiveApplication(
        lambda application: (
            f"Renders a draft config reference as Python source using {application.display_name} pycodify formatters."
        )
    )
    input_contract = ConfigSourceRenderRequest
    output_contract = RenderedSource
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.config_service,
        method=lambda service, request: service.render_source(
            request.config_id,
            clean=request.clean,
        ),
    )


class StartOwnedRuntimeCapability(RuntimeServerCapability):
    wire_name = ToolName("start_owned_runtime")
    cli_command = "runtime-start-owned"
    title = "Start owned execution runtime"
    description = "Explicitly spawn once at an empty local execution pair after native write admission. Returns the exact child handle promptly, without catalogue warming or adopting/replacing any endpoint. Never replay an uncertain startup."
    service = "runtime_server"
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
    service = "runtime_server"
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
    service = "runtime_server"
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
    service = "runtime_server"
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
    service = "runtime_server"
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
    service = "runtime_server"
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
    service = "runtime_server"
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
    """Shared service, mutating, runtime_requirements declarations."""

    service = "runtime_server"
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


class CreatePipelineCapability(PipelineDraftCapability):
    wire_name = ToolName("create_pipeline")
    title = "Create draft pipeline"
    description = FromActiveApplication(
        lambda application: (
            f"Creates an in-memory agent-authored {application.display_name} "
            "pipeline document, using the referenced PipelineConfig or a new "
            "default PipelineConfig."
        )
    )
    service = "pipeline_authoring"
    mutating = True
    side_effects = ("creates_in_memory_pipeline_ref",)
    output_contract = PipelineRef
    input_contract = CreatePipelineRequest
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.pipeline_service,
        method=lambda service, request: service.create_pipeline_from_request(request),
    )


class AddFunctionStepCapability(PipelineDraftCapability):
    wire_name = ToolName("add_function_step")
    title = "Add FunctionStep"
    description = FromActiveApplication(
        lambda application: (
            f"Adds a FunctionStepSpec resolved through the {application.display_name} "
            "function registry."
        )
    )
    service = "pipeline_authoring"
    mutating = True
    side_effects = ("mutates_in_memory_pipeline_ref",)
    input_contract = FunctionStepAddRequest
    output_contract = PipelineSpec
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.pipeline_service,
        method=lambda service, request: service.add_function_step_from_request(request),
    )


class ValidatePipelineCapability(PipelineDraftCapability):
    wire_name = ToolName("validate_pipeline")
    title = "Validate draft pipeline"
    description = FromActiveApplication(
        lambda application: (
            f"Validates function references and constructs the complete "
            f"{application.display_name} PipelineDocument owned by the draft."
        )
    )
    service = "pipeline_authoring"
    exposition = PipelineDraftCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.VALIDATION,
    )
    input_contract = PipelineValidationRequest
    output_contract = PipelineValidationResult
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.pipeline_service,
        method=lambda service, request: service.validate(request.pipeline_id),
    )


class RenderPipelineSourceCapability(PipelineDraftCapability):
    wire_name = ToolName("render_pipeline_source")
    title = "Render pipeline source"
    description = (
        "Renders an authored PipelineDocument as Python source containing its "
        "PipelineConfig and FunctionStep declarations."
    )
    service = "pipeline_authoring"
    input_contract = PipelineSourceRenderRequest
    output_contract = RenderedSource
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.pipeline_service,
        method=lambda service, request: service.render_source(
            request.pipeline_id,
            clean=request.clean,
        ),
    )


class InspectPipelineSourceArtifactPlanCapability(
    MainThreadProgressCapability, PipelineDraftCapability
):
    wire_name = ToolName("inspect_pipeline_source_artifact_plan")
    cli_command = "artifact-plan"
    title = "Inspect source artifact plan"
    description = (
        "Compiles a complete pycodified PipelineDocument with an explicit progress queue "
        "and returns bounded axis, step, group-key, virtual source-workspace, "
        "path, main-flow checkpoint, viewer-streaming, and artifact-output plans."
        " Initialization may persist workspace metadata; the dataset root must be under "
        "an authorized write root. Use an explicitly staged writable dataset when "
        "preserving read-only originals."
        f" Source workspace: {getdoc(SourceWorkspaceSummary)}"
    )
    service = "execution_session"
    mutating = True
    side_effects = ("may_persist_workspace_metadata",)
    exposition = PipelineDraftCapability.exposition.refine(
        workflow_stage=CapabilityWorkflowStage.VALIDATION,
    )
    input_contract = PipelineSourceArtifactPlanInspectionRequest
    output_contract = ArtifactPlanInspection
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.artifact_plan_service,
        method=lambda service, request: service.inspect(request),
    )


@dataclass(frozen=True, slots=True)
class SessionOperationInvocation(AgentDataclassInputMixin, AgentCapabilityInvocation):
    """Invoke one session operation on the context's session."""

    operation: type[SessionOperation]

    def execute(self, context: object, *arguments: object) -> object:
        (request,) = arguments
        return self.operation.invoke(context.session, request)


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

_KERNEL_CAPABILITY_MODULES = (ui_bridge_capabilities, viewer_capabilities)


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


class ArchitectureCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    """Capability that exposes source-backed application architecture facts."""

    exposition = KnowledgeCapability.exposition.refine(
        target_context=CapabilityTargetContext.ARCHITECTURE_MODEL,
    )

    service = "architecture_projection"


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


class GetAuthoringContextCapability(KnowledgeCapability):
    wire_name = ToolName("get_authoring_context")
    cli_command = "authoring-context"
    title = "Get operating guide"
    description = FromActiveApplication(
        lambda application: (
            "Returns bounded operating guidance for choosing and completing "
            f"{application.display_name} workflows. Agents that do not already know "
            f"{application.display_name} should request kind='first_use' for a compact "
            "orientation and intent router before choosing tools, then request only the "
            "task-specific context it recommends. Reuse these operating guides when "
            "resuming work or moving to execution, diagnosis, or result review."
        )
    )
    service = "llm_context"
    input_contract = AuthoringContextRequest
    output_contract = AuthoringContext
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.authoring_context_service,
        method=lambda service, request: service.get_bounded_authoring_context(request),
    )


class ArchitectureTopicsResourceCapability(ArchitectureCapability):
    wire_name = ResourceName("architecture/topics")
    title = "Architecture topics"
    description = FromActiveApplication(
        lambda application: (
            "Lists read-only architecture topics backed by real "
            f"{application.display_name} internal symbols."
        )
    )
    output_contract = ArchitectureTopicPage
    invocation = AgentResourceServiceInvocation(
        service=lambda context: context.architecture_service,
        method=lambda service: service.list_topics(),
    )


class ListArchitectureTopicsCapability(ArchitectureCapability):
    wire_name = ToolName("list_architecture_topics")
    cli_command = "architecture"
    title = "List architecture topics"
    description = "Lists architecture topics available to agents."
    output_contract = ArchitectureTopicPage
    invocation = AgentServiceInvocation(
        service=lambda context: context.architecture_service,
        method=lambda service: service.list_topics(),
    )


class ExplainArchitectureCapability(ArchitectureCapability):
    wire_name = ToolName("explain_architecture")
    cli_command = "architecture-topic"
    cli_aliases = ("explain-architecture",)
    title = "Explain architecture topic"
    description = FromActiveApplication(
        lambda application: (
            f"Explains one {application.display_name} architecture topic using "
            "source-backed internal API symbols."
        )
    )
    input_contract = TOPIC_ID_INPUT
    output_contract = ArchitectureTopic
    invocation = AgentScalarServiceInvocation(
        service=lambda context: context.architecture_service,
        method=lambda service, value: service.explain_topic(value),
    )


class DescribeInternalSymbolCapability(ArchitectureCapability):
    wire_name = ToolName("describe_internal_symbol")
    cli_command = "internal-symbol"
    cli_aliases = ("architecture-symbol",)
    title = "Describe internal symbol"
    description = FromActiveApplication(
        lambda application: (
            "Returns read-only signature/doc/source-location facts for one symbol_id "
            "exposed by the curated architecture topics. Discover topic_ids with "
            f"{ListArchitectureTopicsCapability.name}, then inspect their symbol_ids "
            f"with {ExplainArchitectureCapability.name}; arbitrary Python import paths "
            "are not accepted."
        )
    )
    input_contract = SYMBOL_ID_INPUT
    output_contract = InternalApiSymbol
    invocation = AgentScalarServiceInvocation(
        service=lambda context: context.architecture_service,
        method=lambda service, value: service.describe_internal_symbol(value),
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
    selection = AgentCapabilitySurfaceSelection(
        transport=capability_transport,
        local_profile=(
            FullLocalCapabilitySurfaceProfile()
            if capability_surface_profile is None
            else capability_surface_profile
        ),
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
