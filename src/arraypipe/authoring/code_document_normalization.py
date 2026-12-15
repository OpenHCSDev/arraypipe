"""Normalize editable documents through their declaration's source codec."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import FunctionType
from typing import TypeVar

from formbridge.services.function_pattern_code_document import (
    FunctionPatternCodeDocumentService,
    FunctionPatternValue,
)
from metaclass_registry import AutoRegisterMeta
from metaclass_registry.strategies import NominalTypeStrategyFamilyMixin
from python_introspect import AnnotatedDataclassValidationMixin

from arraypipe.array_callable.function_step_document import (
    FunctionStepDocument,
    FunctionStepDocumentCodec,
)
from arraypipe.config.config_document import ConfigDocumentCodec
from arraypipe.io.pipeline_document import PipelineDocument, PipelineDocumentCodec
from arraypipe.session.code_document import (
    DatasetManagerCodeDocumentAuthority,
    DatasetManagerOrchestratorCodePayload,
)
from arraypipe.array_steps.function_step import FunctionStep

DeclarationT = TypeVar("DeclarationT")


class CodeDocumentNormalizationStrategy(
    NominalTypeStrategyFamilyMixin,
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Normalize source through the authority owned by its declaration type."""

    @classmethod
    def for_declaration_type(
        cls,
        declaration_type: type[DeclarationT],
    ) -> CodeDocumentNormalizationStrategy:
        strategy_types = cls.strategy_types_for_nominal_type(declaration_type)
        if not strategy_types:
            raise TypeError(
                "Code normalization has no registered strategy for declaration type "
                f"{declaration_type.__module__}.{declaration_type.__qualname__}."
            )
        return strategy_types[0]()

    @abstractmethod
    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        """Render source through the declaration authority being edited."""
        raise NotImplementedError


class PipelineDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy):
    value_type = PipelineDocument

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return PipelineDocumentCodec.render(
            PipelineDocumentCodec.from_source(source),
            clean_mode=clean_mode,
        )


class StepDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy):
    value_type = (FunctionStep, FunctionStepDocument)

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return FunctionStepDocumentCodec.render(
            FunctionStepDocumentCodec.from_source(source),
            clean_mode=clean_mode,
        )


class ConfigDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy):
    value_type = AnnotatedDataclassValidationMixin

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        config = ConfigDocumentCodec.from_source(
            source,
            expected_config_type=declaration_type,
        )
        return ConfigDocumentCodec.render(
            config,
            expected_config_type=declaration_type,
            clean_mode=clean_mode,
        )


class CustomFunctionDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy):
    value_type = FunctionType

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        del declaration_type, clean_mode
        compile(source, "<custom-function-document>", "exec")
        return source


class FunctionPatternDocumentNormalizationStrategy(
    CustomFunctionDocumentNormalizationStrategy
):
    value_type = FunctionPatternValue

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        service = FunctionPatternCodeDocumentService()
        return service.generate_complete_function_pattern_code(
            service.pattern_from_source(source),
            clean_mode=clean_mode,
        )


class DatasetManagerDocumentNormalizationStrategy(CodeDocumentNormalizationStrategy):
    value_type = DatasetManagerOrchestratorCodePayload

    def normalize_source(
        self,
        source: str,
        *,
        declaration_type: type[DeclarationT],
        clean_mode: bool,
    ) -> str:
        del declaration_type
        return DatasetManagerCodeDocumentAuthority.render(
            DatasetManagerCodeDocumentAuthority.from_source(source),
            clean_mode=clean_mode,
        )
