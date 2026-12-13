from __future__ import annotations

from inspect import getdoc

from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentFromFieldsServiceInvocation,
    MainThreadProgressCapability,
)
from arraypipe.agent.capability_exposition import (
    AgentCapabilityExposition,
    CapabilityTargetContext,
    CapabilityVisibility,
    CapabilityWorkflowGroup,
    CapabilityWorkflowStage,
)
from arraypipe.agent.capability_invocations import (
    AgentConfigPatchServiceInvocation,
    AgentDataclassRequestServiceInvocation,
    HostedTransportCapabilityMixin,
)
from arraypipe.agent.capability_transport import ToolName
from arraypipe.agent.dto.common import RenderedSource
from arraypipe.agent.dto.config import (
    ConfigPatch,
    ConfigRef,
    ConfigSchema,
    ConfigSchemaRequest,
    ConfigSourceRenderRequest,
    ConfigValidationResult,
)
from arraypipe.agent.dto.execution_artifact_plan_dto import (
    ArtifactPlanInspection,
    PipelineSourceArtifactPlanInspectionRequest,
    SourceWorkspaceSummary,
)
from arraypipe.agent.dto.pipeline import (
    CreatePipelineRequest,
    FunctionStepAddRequest,
    PipelineRef,
    PipelineSourceRenderRequest,
    PipelineSpec,
    PipelineValidationRequest,
    PipelineValidationResult,
)
from arraypipe.application import FromActiveApplication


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
