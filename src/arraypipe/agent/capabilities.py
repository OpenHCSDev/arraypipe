from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast, ClassVar

from python_introspect import to_jsonable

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
    AgentConfigPatchInputMixin,
    AgentScalarInputContract,
    ResourceName,
    ToolName,
    _keyword_parameter,
    _load_capability_extensions,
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
from arraypipe.agent.profile import AgentProfile
from arraypipe.application import Application, FromActiveApplication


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
            CapabilityWorkflowGroup.PLATE_DATA,
            CapabilityWorkflowGroup.UI_SELECTED_PLATE,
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
            CapabilityWorkflowGroup.PLATE_DATA,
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


class SendDebugCommandCapability(ServiceMutatingMixin, RuntimeServerCapability):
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


class ExportDebugArtifactCapability(ServiceMutatingMixin, RuntimeServerCapability):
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
