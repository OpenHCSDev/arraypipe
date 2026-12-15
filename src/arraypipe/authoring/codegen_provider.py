"""Shared assignment rendering and declaration-aware source normalization."""

from __future__ import annotations

from typing import TypeVar

from formbridge.protocols.codegen_provider import CodegenProviderABC
from pycodify import Assignment, generate_python_source

from arraypipe.authoring.code_document_normalization import CodeDocumentNormalizationStrategy
import arraypipe.array_callable.pycodify_formatters  # noqa: F401 — registers shared value formatters

DeclarationT = TypeVar("DeclarationT")


class ArraypipeCodegenProvider(CodegenProviderABC):
    """Render values with pycodify and normalize through their document codecs."""

    def render_assignment(
        self,
        value: object,
        *,
        assignment_name: str,
        header: str,
        clean_mode: bool,
    ) -> str:
        return generate_python_source(
            Assignment(assignment_name, value),
            header=header,
            clean_mode=clean_mode,
        )

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:

        return CodeDocumentNormalizationStrategy.for_declaration_type(
            declaration_type
        ).normalize_source(
            source,
            declaration_type=declaration_type,
            clean_mode=clean_mode,
        )
