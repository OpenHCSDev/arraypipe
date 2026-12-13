from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path

from arraypipe.agent.dto.knowledge import (
    KnowledgeBaseDocumentSummary,
    KnowledgeBaseSectionSummary,
    KnowledgeBaseSourceSpan,
)
from arraypipe.agent.knowledge_manifest_schema import KnowledgeBaseManifestField
from arraypipe.agent.services.knowledge_base_search import (
    _RST_UNDERLINE_LEVELS,
    _is_rst_underline,
)
from arraypipe.agent.services.knowledge_document_projection import (
    KnowledgeDocumentProjection,
    ProseProjection,
)
from python_introspect import JsonObject, JsonValue

from arraypipe.agent.knowledge_layout import (
    KnowledgeDocumentSpecLoader,
    KnowledgeLayoutBase,
)
from arraypipe.application import Application


DEFAULT_MAX_DOCUMENT_CHARS = 12_000


MAX_DOCUMENT_CHARS = 50_000


MAX_SEARCH_HITS = 25


class KnowledgeBaseIssueCode(str, Enum):
    DOCUMENT_MISSING = "knowledge_document_missing"
    DOCUMENT_UNKNOWN = "knowledge_document_unknown"
    QUERY_EMPTY = "knowledge_query_empty"
    SECTION_UNKNOWN = "knowledge_section_unknown"


@dataclass(frozen=True, slots=True)
class KnowledgeBaseDocumentSpec:
    document: KnowledgeBaseDocumentSummary
    projection: type[KnowledgeDocumentProjection] = ProseProjection








def load_document_specs_from_manifest(
    manifest_path: Path,
) -> tuple[KnowledgeBaseDocumentSpec, ...]:
    """Load knowledge-base document specs from the source manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("Knowledge-base manifest root must be a JSON object")
    documents = _manifest_sequence(manifest, KnowledgeBaseManifestField.DOCUMENTS)
    specs = tuple(_manifest_document_spec(document) for document in documents)
    if not specs:
        raise ValueError("Knowledge-base manifest must declare at least one document")
    return specs


def load_document_specs_from_directory(
    repo_root: Path,
    docs_dir: Path,
    *,
    tags: tuple[str, ...] = (),
) -> tuple[KnowledgeBaseDocumentSpec, ...]:
    """Derive knowledge-base document specs directly from markdown files in ``docs_dir``."""
    docs_root = (repo_root / docs_dir).resolve()
    if not docs_root.is_dir():
        return ()
    specs: list[KnowledgeBaseDocumentSpec] = []
    for path in sorted(docs_root.glob("*.md")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        lines = tuple(text.splitlines())
        sections = _parse_sections(lines)
        title = sections[0].title if sections else path.stem.replace("_", " ").replace("-", " ").title()
        summary = _first_prose_summary(lines, fallback=title)
        document_id = re.sub(r"[^a-z0-9]+", "_", path.stem.casefold()).strip("_") or "document"
        source_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
        specs.append(
            KnowledgeBaseDocumentSpec(
                KnowledgeBaseDocumentSummary(
                    document_id=document_id,
                    title=title,
                    summary=summary,
                    source_path=source_path,
                    tags=tags,
                    section_count=len(sections),
                ),
                projection=ProseProjection,
            )
        )
    return tuple(specs)


def _first_prose_summary(lines: tuple[str, ...], *, fallback: str) -> str:
    """Return the first non-heading prose line of a markdown document."""
    in_code_block = False
    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or not stripped:
            continue
        if _MARKDOWN_HEADING_RE.match(stripped) is not None:
            continue
        if stripped.startswith(("|", "---", "<!--")):
            continue
        return stripped[:240]
    return fallback


class DefaultKnowledgeDocumentSpecLoader(
    KnowledgeDocumentSpecLoader[KnowledgeBaseDocumentSpec]
):
    """Default spec loader supporting both manifest-backed and directory-backed layouts."""

    def from_manifest(self, manifest_path: Path) -> tuple[KnowledgeBaseDocumentSpec, ...]:
        return load_document_specs_from_manifest(manifest_path)

    def from_directory(
        self,
        repo_root: Path,
        docs_dir: Path,
        *,
        tags: tuple[str, ...] = (),
    ) -> tuple[KnowledgeBaseDocumentSpec, ...]:
        return load_document_specs_from_directory(repo_root, docs_dir, tags=tags)


_DEFAULT_DOCUMENT_SPEC_LOADER = DefaultKnowledgeDocumentSpecLoader()


@lru_cache(maxsize=8)
def _cached_document_specs_for_layout(
    layout: KnowledgeLayoutBase,
) -> tuple[KnowledgeBaseDocumentSpec, ...]:
    return layout.load_document_specs(_DEFAULT_DOCUMENT_SPEC_LOADER)


def default_document_specs() -> tuple[KnowledgeBaseDocumentSpec, ...]:
    """Return the source-backed default knowledge-base document specs."""
    return _cached_document_specs_for_layout(Application.active().knowledge_layout)


def _manifest_document_spec(document: JsonObject) -> KnowledgeBaseDocumentSpec:
    return KnowledgeBaseDocumentSpec(
        KnowledgeBaseDocumentSummary(
            document_id=_manifest_string(
                document,
                KnowledgeBaseManifestField.DOCUMENT_ID,
            ),
            title=_manifest_string(document, KnowledgeBaseManifestField.TITLE),
            summary=_manifest_string(document, KnowledgeBaseManifestField.SUMMARY),
            source_path=_manifest_string(
                document,
                KnowledgeBaseManifestField.SOURCE_PATH,
            ),
            tags=_manifest_string_tuple(document, KnowledgeBaseManifestField.TAGS),
            section_count=_manifest_int(
                document,
                KnowledgeBaseManifestField.SECTION_COUNT,
            ),
        ),
        projection=KnowledgeDocumentProjection.named(
            _manifest_optional_string(
                document,
                KnowledgeBaseManifestField.PROJECTION,
                default=ProseProjection.projection_name,
            )
        ),
    )


def _manifest_optional_string(
    document: JsonObject, field: KnowledgeBaseManifestField, *, default: str
) -> str:
    if field.value not in document:
        return default
    return _manifest_string(document, field)


def _manifest_value(
    document: JsonObject, field: KnowledgeBaseManifestField
) -> JsonValue:
    if field.value not in document:
        raise ValueError(f"Knowledge-base manifest document missing {field.value!r}")
    return document[field.value]


def _manifest_string(document: JsonObject, field: KnowledgeBaseManifestField) -> str:
    value = _manifest_value(document, field)
    if not isinstance(value, str):
        raise ValueError(
            f"Knowledge-base manifest field {field.value!r} must be a string"
        )
    return value


def _manifest_int(document: JsonObject, field: KnowledgeBaseManifestField) -> int:
    value = _manifest_value(document, field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Knowledge-base manifest field {field.value!r} must be an integer"
        )
    return value


def _manifest_sequence(
    document: JsonObject,
    field: KnowledgeBaseManifestField,
) -> tuple[JsonObject, ...]:
    value = _manifest_value(document, field)
    if not isinstance(value, list):
        raise ValueError(
            f"Knowledge-base manifest field {field.value!r} must be a list"
        )
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Knowledge-base manifest field {field.value!r} must contain objects"
            )
    return tuple(value)


def _manifest_string_tuple(
    document: JsonObject,
    field: KnowledgeBaseManifestField,
) -> tuple[str, ...]:
    value = _manifest_value(document, field)
    if not isinstance(value, list):
        raise ValueError(
            f"Knowledge-base manifest field {field.value!r} must be a list"
        )
    for item in value:
        if not isinstance(item, str):
            raise ValueError(
                f"Knowledge-base manifest field {field.value!r} must contain strings"
            )
    return tuple(value)




_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")




def _parse_sections(lines: tuple[str, ...]) -> tuple[KnowledgeBaseSectionSummary, ...]:
    sections = _parse_markdown_sections(lines)
    if not sections:
        sections = _parse_rst_sections(lines)
    return KnowledgeBaseSectionHierarchy(
        sections=sections,
        line_count=len(lines),
    ).with_end_lines()


def _parse_markdown_sections(
    lines: tuple[str, ...],
) -> tuple[KnowledgeBaseSectionSummary, ...]:
    sections: list[KnowledgeBaseSectionSummary] = []
    id_authority = UniqueSectionIdAuthority()
    for line_number, line in enumerate(lines, start=1):
        match = _MARKDOWN_HEADING_RE.match(line)
        if match is None:
            continue
        title = match.group(2).strip()
        sections.append(
            KnowledgeBaseSectionSummary(
                section_id=id_authority.next(title, line_number),
                title=title,
                level=len(match.group(1)),
                span=KnowledgeBaseSourceSpan(
                    start_line=line_number,
                    end_line=line_number,
                ),
            )
        )
    return tuple(sections)


def _parse_rst_sections(
    lines: tuple[str, ...],
) -> tuple[KnowledgeBaseSectionSummary, ...]:
    sections: list[KnowledgeBaseSectionSummary] = []
    id_authority = UniqueSectionIdAuthority()
    for index in range(len(lines) - 1):
        title = lines[index].strip()
        underline = lines[index + 1].strip()
        if not title:
            continue
        if not _is_rst_underline(underline, title):
            continue
        marker = next(iter(set(underline)))
        line_number = index + 1
        sections.append(
            KnowledgeBaseSectionSummary(
                section_id=id_authority.next(title, line_number),
                title=title,
                level=_RST_UNDERLINE_LEVELS[marker],
                span=KnowledgeBaseSourceSpan(
                    start_line=line_number,
                    end_line=line_number,
                ),
            )
        )
    return tuple(sections)


@dataclass(frozen=True, slots=True)
class KnowledgeBaseSectionHierarchy:
    sections: tuple[KnowledgeBaseSectionSummary, ...]
    line_count: int

    def with_end_lines(self) -> tuple[KnowledgeBaseSectionSummary, ...]:
        completed: list[KnowledgeBaseSectionSummary] = []
        for index, section in enumerate(self.sections):
            next_start_line = self.line_count + 1
            for candidate in self.sections[index + 1 :]:
                if candidate.level <= section.level:
                    next_start_line = candidate.span.start_line
                    break
            completed.append(
                section.with_span(section.span.close_before(next_start_line))
            )
        return tuple(completed)


@dataclass(slots=True)
class UniqueSectionIdAuthority:
    used_ids: set[str] = field(default_factory=set)

    def next(self, title: str, line_number: int) -> str:
        section_id = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
        if not section_id:
            section_id = f"section-{line_number}"
        if section_id in self.used_ids:
            section_id = f"{section_id}-{line_number}"
        self.used_ids.add(section_id)
        return section_id
