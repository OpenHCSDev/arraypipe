"""Pluggable compile-time validators registered by domains on the kernel.

A :class:`PipelineCompileValidator` is bound once per compilation from the
resolved global config and runs inside :class:`~arraypipe.array_pipeline.compiler.PipelineCompiler`
before any execution starts: first across the whole pipeline request, then
across each compiled axis session. Domains register validators from their
``AxisFamily.extension_modules``; the kernel calls only this family.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import ClassVar

from arraypipe.dataset_sources.discovery import domain_registry_config
from metaclass_registry import AutoRegisterMeta


class CompileValidationError(ValueError):
    """Deterministic pre-execution failure reported by a domain compile validator."""

    def __init__(self, validator_name: str, failures: Sequence[str]) -> None:
        self.validator_name = validator_name
        self.failures = tuple(failures)
        bullet_lines = "\n- ".join(self.failures)
        super().__init__(
            f"Compile validator {validator_name!r} failed before execution:\n- {bullet_lines}"
        )


class PipelineCompileValidator(ABC, metaclass=AutoRegisterMeta):
    """One domain-registered compile-time verification pass."""

    __registry_config__ = domain_registry_config(
        key_attribute="validator_name",
        registry_name="pipeline compile validator",
    )
    validator_name: ClassVar[str | None] = None
    order: ClassVar[int] = 0

    @classmethod
    def bind(cls, global_config: GlobalPipelineConfig) -> PipelineCompileValidator:
        """Bind this validator for one compilation (override if config-dependent)."""
        del global_config
        return cls()

    def validate_pipeline(self, request: AxisCompilationRequest) -> Sequence[str]:
        """Validate the resolved pipeline before per-axis compilation begins."""
        del request
        return ()

    def validate_session(self, session: CompilationSession) -> Sequence[str]:
        """Validate one compiled axis session after plans and devices are assigned."""
        del session
        return ()

    # -- the family as the compiler uses it -----------------------------------

    @staticmethod
    def bind_all(
        global_config: GlobalPipelineConfig,
    ) -> tuple[PipelineCompileValidator, ...]:
        ordered_types = sorted(
            PipelineCompileValidator.__registry__.values(),
            key=lambda validator_type: (
                validator_type.order,
                validator_type.validator_name or "",
            ),
        )
        return tuple(
            validator_type.bind(global_config) for validator_type in ordered_types
        )

    @staticmethod
    def validate_all_pipelines(
        validators: Sequence[PipelineCompileValidator],
        request: AxisCompilationRequest,
    ) -> None:
        for validator in validators:
            failures = tuple(validator.validate_pipeline(request))
            if failures:
                raise CompileValidationError(
                    validator.validator_name or type(validator).__name__,
                    failures,
                )

    @staticmethod
    def validate_all_sessions(
        validators: Sequence[PipelineCompileValidator],
        session: CompilationSession,
    ) -> None:
        for validator in validators:
            failures = tuple(validator.validate_session(session))
            if failures:
                raise CompileValidationError(
                    validator.validator_name or type(validator).__name__,
                    failures,
                )


__all__ = ["CompileValidationError", "PipelineCompileValidator"]
