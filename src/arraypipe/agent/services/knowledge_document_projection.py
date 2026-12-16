"""How a knowledge document becomes display lines, and how its sections behave.

Each manifest document names its projection. Prose is the default; an
application adds its own projections from its agent profile.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from arraypipe.agent.dto.knowledge import (
    KnowledgeBaseDocumentSummary,
    KnowledgeBaseSectionSummary,
)
from arraypipe.agent.profile import AgentProfile
from arraypipe.agent.services.knowledge_base_search import (
    KnowledgeBaseSearchQuery,
    _native_example_query_is_specific_to_source,
    _native_example_source_files,
)
from arraypipe.application import Application
from formbridge.contracts import AgentError
from metaclass_registry import AutoRegisterMeta
import re
from collections.abc import Iterable
from arraypipe.agent.dto.config import ConfigFieldSchema
from arraypipe.agent.services.config_declarations import agent_config_declaration_from_request


@dataclass(frozen=True)
class ProjectedDocument:
    """A document's display lines. Members override how its sections behave."""

    lines: tuple[str, ...]

    def with_sections(
        self, sections: tuple[KnowledgeBaseSectionSummary, ...]
    ) -> ProjectedDocument:
        """Bind the sections parsed from these lines."""
        return self

    def section_content_lines(
        self, section: KnowledgeBaseSectionSummary
    ) -> tuple[tuple[str, ...], AgentError | None]:
        return section.span.line_slice(self.lines), None

    def search_score(
        self,
        query: KnowledgeBaseSearchQuery,
        section: KnowledgeBaseSectionSummary,
        section_text: str,
        score: int,
    ) -> int:
        return score


class KnowledgeDocumentProjection(ABC, metaclass=AutoRegisterMeta):
    """One way of projecting a knowledge document, named by the manifest."""

    __registry_key__ = "projection_name"
    __skip_if_no_key__ = True

    projection_name: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def project(
        cls,
        document: KnowledgeBaseDocumentSummary,
        text: str,
        *,
        source_path: Path,
        repo_root: Path,
    ) -> ProjectedDocument: ...

    @classmethod
    def named(cls, name: str) -> type[KnowledgeDocumentProjection]:
        """The projection a manifest names, the active application's own included."""
        AgentProfile.active()
        return cls.__registry__[name]


class ProseProjection(KnowledgeDocumentProjection):
    """Documentation text, with its config-reference directives expanded."""

    projection_name = "prose"

    @classmethod
    def project(cls, document, text, *, source_path, repo_root) -> ProjectedDocument:
        return ProjectedDocument(
            lines=expand_config_reference_directives(tuple(text.splitlines()))
        )


@dataclass(frozen=True)
class NativeExampleSourceDocument(ProjectedDocument):
    """Prose followed by the source of every Python example it lists."""

    @staticmethod
    def _is_source_section(section: KnowledgeBaseSectionSummary) -> bool:
        return section.title.endswith(".py")

    def search_score(self, query, section, section_text, score) -> int:
        if self._is_source_section(section) and not (
            _native_example_query_is_specific_to_source(query)
        ):
            return max(0, score - 80)
        return score


class NativeExampleSourceProjection(KnowledgeDocumentProjection):
    """Index the Python examples a document lists, with their source."""

    projection_name = "native_example_source"

    @classmethod
    def project(cls, document, text, *, source_path, repo_root) -> ProjectedDocument:
        lines = expand_config_reference_directives(tuple(text.splitlines()))
        return NativeExampleSourceDocument(
            lines=(*lines, *cls._source_index_lines(lines, repo_root))
        )

    @staticmethod
    def _source_index_lines(
        lines: tuple[str, ...], repo_root: Path
    ) -> tuple[str, ...]:
        source_files = _native_example_source_files(
            lines, Application.active().knowledge_layout.python_source_root(repo_root)
        )
        if not source_files:
            return ()

        projected_lines = [
            "",
            "Native Example Source Index",
            "---------------------------",
            "",
            "Generated from the Python paths declared in the Native "
            f"{Application.active().display_name} "
            "Examples section. Use the file-path section ids to inspect actual "
            "source without duplicating example code in the documentation.",
            "",
        ]
        for source_file in source_files:
            projected_lines.append(
                f"* ``{source_file.relative_path.as_posix()}`` "
                f"({source_file.line_count} lines)"
            )

        for source_file in source_files:
            title = source_file.relative_path.as_posix()
            projected_lines.extend(("", title, "-" * len(title), ""))
            projected_lines.append(f"Source path: {title}")
            projected_lines.append(f"Lines included: {source_file.line_count}")
            projected_lines.extend(("", ".. code-block:: python", ""))
            projected_lines.extend(
                f"   {line}" if line else ""
                for line in source_file.source_text.splitlines()
            )
        return tuple(projected_lines)


def _literal_values(values: Iterable[str]) -> str:
    return ", ".join(f"``{value}``" for value in values)


def _render_field(field: ConfigFieldSchema) -> tuple[str, ...]:
    description = " ".join((field.description or "").split())
    if not description:
        raise ValueError(
            "Configuration reference cannot render an undocumented field: "
            f"{field.path} ({field.declaring_type})"
        )
    if field.required:
        default_fact = "Default: required"
    elif field.default_repr is None:
        default_fact = "Default: ``None``"
    else:
        default_fact = f"Default: ``{field.default_repr}``"
    facts = [
        f"Type: ``{field.type_repr}``",
        default_fact,
    ]
    if field.enum_values:
        facts.append(f"Accepted values: {_literal_values(field.enum_values)}")
    if field.registry_values:
        facts.append(f"Registered values: {_literal_values(field.registry_values)}")
    if field.inheritable:
        facts.append("Inheritance: unresolved ``None`` inherits from the wider scope")
    if field.declaring_type:
        facts.append(f"Declared by: ``{field.declaring_type}``")
    return (
        f"``{field.path}``",
        f"  {description}",
        "",
        *(f"  * {fact}" for fact in facts),
        "",
    )


def _render_config_reference(config_name: str) -> tuple[str, ...]:
    declaration = agent_config_declaration_from_request(config_name)
    fields = tuple(
        field for field in declaration.reflected_fields() if not field.ui_hidden
    )
    config_type_name = declaration.display_name()
    roots = tuple(
        dict.fromkeys(re.split(r"[.\[]", field.path, maxsplit=1)[0] for field in fields)
    )
    fields_by_root = tuple(
        (
            root,
            tuple(
                candidate
                for candidate in fields
                if candidate.path == root
                or candidate.path.startswith(f"{root}.")
                or candidate.path.startswith(f"{root}[]")
            ),
        )
        for root in roots
    )
    standalone_fields = tuple(
        group_fields[0]
        for _, group_fields in fields_by_root
        if len(group_fields) == 1
    )
    groups = (
        *(
            ((f"{config_type_name}: root fields", standalone_fields),)
            if standalone_fields
            else ()
        ),
        *(
            (f"{config_type_name}: {root}", group_fields)
            for root, group_fields in fields_by_root
            if len(group_fields) > 1
        ),
    )
    rendered_groups = tuple(
        line
        for group_name, group_fields in groups
        for line in (
            group_name,
            "^" * len(group_name),
            "",
            *(line for field in group_fields for line in _render_field(field)),
        )
    )
    return (
        f"Configuration type: ``{config_type_name}``",
        "",
        f"Authoring path: ``{declaration.authoring_path}``",
        "",
        *rendered_groups,
    )


def expand_config_reference_directives(
    lines: tuple[str, ...],
) -> tuple[str, ...]:
    """Expand declared config-reference directives for non-Sphinx consumers."""

    directive = f"{Application.active().name}-config-reference"
    directive_pattern = re.compile(
        rf"\.\.\s+{re.escape(directive)}::(?:\s+(?P<config_name>\S+))?\s*"
    )
    matches = tuple(
        (index, match)
        for index, line in enumerate(lines)
        if (match := directive_pattern.fullmatch(line)) is not None
    )
    if not matches:
        return lines

    expanded: list[str] = []
    match_by_index = dict(matches)
    for index, line in enumerate(lines):
        match = match_by_index.get(index)
        if match is None:
            expanded.append(line)
            continue
        config_name = match.group("config_name")
        if config_name is None:
            raise ValueError(f"{directive} requires a config owner argument")
        expanded.extend(_render_config_reference(config_name))
    return tuple(expanded)
