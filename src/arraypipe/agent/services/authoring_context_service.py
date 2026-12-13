"""Domain-neutral authoring-context section registry and bounded renderer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import ClassVar

from arraypipe.agent.authoring_context_declarations import AuthoringContextDeclaration
from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.authoring import AuthoringContext, AuthoringContextRequest
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.services.config_service import ConfigService
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
)
from arraypipe.agent.services.knowledge_base_service import KnowledgeBaseService
from arraypipe.registry import KeyedAutoRegistry


class AuthoringContextSection(KeyedAutoRegistry, ABC, registry_key="section_id"):
    """Nominal section rendered into authoring contexts that share its tags."""

    __registry__: ClassVar[dict[str, type[AuthoringContextSection]]] = {}

    section_id: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        raise NotImplementedError

    @classmethod
    def context_facets(cls) -> tuple[type[AuthoringContextDeclaration], ...]:
        return AuthoringContextDeclaration.facets_for(cls)

    @classmethod
    def belongs_to(cls, context: type[AuthoringContextDeclaration]) -> bool:
        context_facets = context.context_facets()
        return any(facet in context_facets for facet in cls.context_facets())


class StaticAuthoringContextSection(AuthoringContextSection):
    """Authoring-context section with declaration-owned static content."""

    content: ClassVar[str]

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return cls.content


def render_authoring_context_sections(
    context: type[AuthoringContextDeclaration],
    service: AgentAuthoringContextService,
) -> tuple[str, ...]:
    """Render one intent header, its matching sections, and bounded deepening links."""
    route = context.require_route()
    sections = tuple(
        section_type.render(service)
        for section_type in AuthoringContextSection.__registry__.values()
        if section_type.belongs_to(context)
    )
    header = f"=== {route.title.upper()} ===\nUse this context when {route.use_when}."
    deepening = service.render_knowledge_targets(context)
    return tuple(part for part in (header, *sections, deepening) if part)


class AgentAuthoringContextService:
    """Build bounded, registry-grounded context for agents authoring workflows."""

    def __init__(
        self,
        function_catalog: FunctionCatalogServiceABC,
        config_service: ConfigService | None = None,
        knowledge_base: KnowledgeBaseService | None = None,
        *,
        max_functions: int = 25,
        max_config_fields: int = 8,
    ) -> None:
        self._function_catalog = function_catalog
        self._config_service = config_service or ConfigService()
        self._knowledge_base = knowledge_base or KnowledgeBaseService()
        self._max_functions = max_functions
        self._max_config_fields = max_config_fields

    @property
    def function_catalog(self) -> FunctionCatalogServiceABC:
        return self._function_catalog

    @property
    def config_service(self) -> ConfigService:
        return self._config_service

    @property
    def knowledge_base(self) -> KnowledgeBaseService:
        return self._knowledge_base

    @property
    def max_functions(self) -> int:
        return self._max_functions

    @property
    def max_config_fields(self) -> int:
        return self._max_config_fields

    def get_authoring_context(self, kind: str = "first_use") -> AuthoringContext:
        context_declaration = AuthoringContextDeclaration.from_request(kind)
        return AuthoringContext(
            schema_version=SCHEMA_VERSION,
            kind=context_declaration.require_kind(),
            content="\n\n".join(
                render_authoring_context_sections(context_declaration, self)
            ),
        )

    def render_knowledge_targets(
        self,
        context: type[AuthoringContextDeclaration],
    ) -> str:
        """Project declaration-owned deepening targets from the live KB catalog."""
        targets = context.require_route().knowledge_targets
        if not targets:
            return ""
        catalog = self.knowledge_base.list_documents()
        documents_by_id = {
            document.document_id: document for document in catalog.documents
        }
        lines = [
            "=== DEEPEN ONLY WHEN NEEDED ===",
            (
                f"Retrieve one relevant source-backed target with "
                f"{agent_capabilities.get_knowledge_document.name}; use its returned "
                "section ids to narrow further instead of loading every document."
            ),
        ]
        for target in targets:
            try:
                document = documents_by_id[target.document_id]
            except KeyError as exc:
                raise RuntimeError(
                    f"Authoring context {context.require_kind()!r} targets unknown "
                    f"knowledge document {target.document_id!r}."
                ) from exc
            target_id = target.document_id
            target_id = target.for_target_render_knowledge_targets(target_id)
            lines.append(f"- {target_id} — {document.title}")
        return "\n".join(lines)

    def get_bounded_authoring_context(
        self,
        request: AuthoringContextRequest,
    ) -> AuthoringContext:
        if request.max_chars < 0:
            raise ValueError("max_chars must be nonnegative.")
        context = self.get_authoring_context(request.kind)
        if len(context.content) <= request.max_chars:
            return context
        return replace(
            context,
            content=(
                context.content[: request.max_chars]
                + f"\n...<truncated {len(context.content) - request.max_chars} chars>"
            ),
        )
