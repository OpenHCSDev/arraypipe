from __future__ import annotations

from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentFromFieldsServiceInvocation,
    AgentServiceInvocation,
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
    AgentDataclassRequestServiceInvocation,
    AgentResourceServiceInvocation,
    AgentScalarServiceInvocation,
    HostedTransportCapabilityMixin,
)
from arraypipe.agent.capability_transport import (
    SYMBOL_ID_INPUT,
    TOPIC_ID_INPUT,
    ResourceName,
    ToolName,
)
from arraypipe.agent.dto.architecture import (
    ArchitectureTopic,
    ArchitectureTopicPage,
    InternalApiSymbol,
)
from arraypipe.agent.dto.authoring import AuthoringContext, AuthoringContextRequest
from arraypipe.agent.dto.knowledge import (
    KnowledgeBaseCatalog,
    KnowledgeBaseDocument,
    KnowledgeBaseDocumentRequest,
    KnowledgeBaseSearchRequest,
    KnowledgeBaseSearchResult,
)
from arraypipe.application import FromActiveApplication


class KnowledgeCapability(AgentCapabilityDeclaration):
    """Capability that exposes bounded documentation or authoring context."""

    service = "knowledge_base"
    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.KNOWLEDGE,
        workflow_stage=CapabilityWorkflowStage.CONTEXT,
        target_context=CapabilityTargetContext.KNOWLEDGE_BASE,
        visibility=CapabilityVisibility.BEGINNER,
    )


class KnowledgeCatalogCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    """Hosted capability returning the bounded knowledge-base document catalog."""

    data_exposure = ("local_documentation_paths",)
    output_contract = KnowledgeBaseCatalog


class KnowledgeResourceCapability(KnowledgeCatalogCapability):
    wire_name = ResourceName("knowledge")
    title = FromActiveApplication(
        lambda application: f"{application.display_name} agent knowledge base"
    )
    description = FromActiveApplication(
        lambda application: (
            f"Lists source-backed {application.display_name} documentation available to agents."
        )
    )
    invocation = AgentResourceServiceInvocation(
        service=lambda context: context.knowledge_base_service,
        method=lambda service: service.list_documents(),
    )


class ListKnowledgeDocumentsCapability(KnowledgeCatalogCapability):
    wire_name = ToolName("list_knowledge_documents")
    cli_command = "knowledge"
    title = "List knowledge documents"
    description = FromActiveApplication(
        lambda application: (
            f"Lists source-backed {application.display_name} documentation available through the MCP knowledge base."
        )
    )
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


class ArchitectureCapability(
    HostedTransportCapabilityMixin,
    KnowledgeCapability,
):
    """Capability that exposes source-backed application architecture facts."""

    exposition = KnowledgeCapability.exposition.refine(
        target_context=CapabilityTargetContext.ARCHITECTURE_MODEL,
    )

    service = "architecture_projection"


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
