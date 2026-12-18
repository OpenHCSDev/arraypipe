from __future__ import annotations

from typing import ClassVar

from arraypipe.agent.capability_declarations import (
    AgentFromFieldsServiceInvocation,
    ProgressAcknowledgedCapability,
)
from arraypipe.agent.capability_exposition import (
    AgentCapabilityExposition,
    CapabilityTargetContext,
    CapabilityVisibility,
    CapabilityWorkflowGroup,
    CapabilityWorkflowStage,
)
from arraypipe.agent.capability_invocations import (
    AgentDataclassRequestServiceInvocation,
    HostedTransportCapabilityMixin,
)
from arraypipe.agent.capability_transport import ToolName
from arraypipe.agent.dto.custom_function_registration_dto import (
    CustomFunctionRegistrationHandle,
    CustomFunctionRegistrationObservation,
    CustomFunctionPublicationRequest,
    CustomFunctionRegistrationRequest,
    CustomFunctionRegistrationResult,
    CustomFunctionUpdateRequest,
)
from arraypipe.agent.dto.execution_connection import ExecutionConnectionSpec
from arraypipe.agent.dto.functions import (
    FunctionCatalogPage,
    FunctionCatalogPreparationHandle,
    FunctionCatalogPreparationState,
    FunctionDetail,
    FunctionDetailRequest,
    FunctionSearchRequest,
)
from arraypipe.application import FromActiveApplication


class FunctionCatalogCapability(ProgressAcknowledgedCapability):
    """Capability that reads or extends the processing-function catalog."""

    service = "function_catalog"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.FUNCTION_AUTHORING,
        workflow_stage=CapabilityWorkflowStage.AUTHORING,
        target_context=CapabilityTargetContext.FUNCTION_REGISTRY,
        visibility=CapabilityVisibility.BEGINNER,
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


class FunctionCatalogPreparationCapability(FunctionCatalogCapability):
    """Capability managing owned-endpoint native function-catalog preparation."""

    service = "endpoint_function_catalog"
    output_contract = FunctionCatalogPreparationState


class StartFunctionCatalogPreparationCapability(FunctionCatalogPreparationCapability):
    wire_name = ToolName("start_function_catalog_preparation")
    cli_command = "start-function-catalog-preparation"
    title = "Start catalog preparation"
    description = "Starts/coalesces existing native catalog/kernel preparation at an explicit owned port. Returns promptly with the exact process-incarnation handle; no custom source is submitted. Observe status, then register only once ready."
    mutating = True
    side_effects = ("prepares_function_catalog", "writes_declared_kernel_caches")
    input_contract = ExecutionConnectionSpec
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.start_catalog_preparation(request),
    )


class GetFunctionCatalogPreparationStatusCapability(
    FunctionCatalogPreparationCapability
):
    wire_name = ToolName("get_function_catalog_preparation_status")
    cli_command = "get-function-catalog-preparation-status"
    title = "Observe catalog preparation"
    description = "Returns the existing preparation future's current state/progress promptly. Use the exact returned connection/process handle; stale owners reject without starting or replacing a runtime."
    input_contract = FunctionCatalogPreparationHandle
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.catalog_preparation_status(request),
    )


class CancelFunctionCatalogPreparationCapability(FunctionCatalogPreparationCapability):
    wire_name = ToolName("cancel_function_catalog_preparation")
    cli_command = "cancel-function-catalog-preparation"
    title = "Cancel owned catalog preparation"
    description = "Signals cancellation of the same incarnation-bound preparation future without blocking for child cleanup. Observe status until terminal; it does not restart preparation or submit custom source."
    mutating = True
    side_effects = ("cancels_function_catalog_preparation",)
    input_contract = FunctionCatalogPreparationHandle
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
    exposition = FunctionCatalogCapability.exposition.refine(
        visibility=CapabilityVisibility.STANDARD,
    )
    mutating = True
    side_effects = ("writes_custom_function_file", "updates_function_registry")
    input_contract: ClassVar[type[CustomFunctionPublicationRequest]] = CustomFunctionRegistrationRequest
    output_contract = CustomFunctionRegistrationResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.register_custom_function(request),
    )


class UpdateCustomFunctionCapability(RegisterCustomFunctionCapability):
    wire_name = ToolName("update_custom_function")
    cli_command = "update-custom-function"
    title = "Update custom function"
    description = (
        "Atomically replaces an existing persisted custom function through "
        "CustomFunctionManager. Requires old_name, the replacement function_name, "
        "source_code and the endpoint's exact storage_dir. Both source paths must "
        "be writable before source evaluation. Uses the existing endpoint process "
        "and catalog-readiness checks. Preserve uncertain results and observe "
        "their handle; never replay an update or rename source as a workaround."
    )
    input_contract = CustomFunctionUpdateRequest


class ObserveCustomFunctionRegistrationCapability(FunctionCatalogCapability):
    wire_name = ToolName("get_custom_function_registration_status")
    cli_command = "get-custom-function-registration-status"
    title = "Observe custom registration source"
    description = "Read exact publication/persistence proofs through the original native owners using observation_handle. Does not evaluate/load source or prepare a catalog. Missing evidence stays not_observed; it never authorizes registration replay or proves original mutation did not occur."
    exposition = FunctionCatalogCapability.exposition.refine(
        visibility=CapabilityVisibility.STANDARD,
    )
    input_contract = CustomFunctionRegistrationHandle
    output_contract = CustomFunctionRegistrationObservation
    invocation = AgentDataclassRequestServiceInvocation(
        service=lambda context: context.endpoint_function_catalog,
        method=lambda service, request: service.observe_custom_function_registration(
            request
        ),
    )
