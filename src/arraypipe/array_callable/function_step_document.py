"""Python document for one FunctionStep."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority, approved_function_step_symbols
from arraypipe.array_steps.function_step import FunctionStep
from pycodify import SourceDocument

import arraypipe.array_callable.pycodify_formatters


@dataclass(frozen=True, slots=True)
class FunctionStepDocument(SourceDocument):
    """Normalized public declaration for one FunctionStep."""

    HEADER = "# Function Step"

    step: FunctionStep

    @classmethod
    def approved_source_symbols(cls) -> Mapping[str, Callable[..., object]]:
        return approved_function_step_symbols()

    @classmethod
    def from_value(cls, step: FunctionStep) -> FunctionStepDocument:
        """Build a document from one typed and transport-normalized step."""
        cls._require_step(step)
        normalized_step = FunctionStepTransportAuthority.normalize_step(step)
        cls._require_step(normalized_step)
        return cls(step=normalized_step)

    @classmethod
    def from_validated_namespace(
        cls,
        namespace: Mapping[str, object],
    ) -> FunctionStepDocument:
        """Read the public step assignment from an executed namespace."""
        return cls.from_value(cls.from_namespace(namespace).step)

    @classmethod
    def from_validated_source(cls, source: str) -> FunctionStepDocument:
        """Execute Python source and read its FunctionStep assignment."""
        return cls.from_value(cls.from_source(source).step)

    def render(self, *, clean_mode: bool = True) -> str:
        """Render a validated FunctionStep document as reviewable Python source."""
        return self.from_value(self.step).to_source(
            header=self.HEADER,
            clean_mode=clean_mode,
        )

    @staticmethod
    def _require_step(value: object) -> None:
        if not isinstance(value, FunctionStep):
            raise TypeError(f"step must be a FunctionStep, got {type(value).__name__}.")
