"""Shared DTOs for an application's headless agent API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from formbridge.contracts import AgentCliRequest, AgentError, AgentWarning



SCHEMA_VERSION = "arraypipe.agent.v1"


@dataclass(frozen=True)
class NamedKindFields:
    """Shared name and kind fields for artifact summary and specification DTOs."""

    name: str
    kind: str


@dataclass(frozen=True, kw_only=True)
class SchemaVersionedOkResult:
    """Shared schema_version and ok status fields for MCP/registration payloads."""

    schema_version: str
    ok: bool


@dataclass(frozen=True, kw_only=True)
class TitledSummaryFields:
    """Shared title and summary fields for documentation and architecture summaries."""

    title: str
    summary: str


@dataclass(frozen=True, kw_only=True)
class AgentDiagnosticsFields:
    """Shared structured error and warning tuples on agent DTOs."""

    errors: tuple[AgentError, ...] = ()
    warnings: tuple[AgentWarning, ...] = ()


@dataclass(frozen=True, kw_only=True)
class SchemaVersionedErrorsFields:
    """Shared schema_version and errors fields for error-bearing agent results."""

    schema_version: str
    errors: tuple[AgentError, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ExceptionDiagnosticFields:
    """Shared exception type name and message for structured failure payloads."""

    exception_type: str
    message: str

    @classmethod
    def from_exception(cls, exception: BaseException) -> Self:
        return cls(
            exception_type=type(exception).__name__,
            message=str(exception),
        )


@dataclass(frozen=True, slots=True)
class RenderedSource:
    schema_version: str
    title: str
    source: str
    mime_type: str = "text/x-python"


@dataclass(frozen=True, kw_only=True)
class ImageSampleWindowFields:
    """Shared spatial sample window bounds and element cap across plate/viewer DTOs."""

    y: int = 0
    x: int = 0
    height: int = 32
    width: int = 32
    max_array_elements: int = 4096


@dataclass(frozen=True, kw_only=True)
class DescriptionFields:
    """Shared optional description field for agent DTOs."""

    __slots__ = ()

    description: str | None = None


@dataclass(frozen=True, kw_only=True)
class NamedDescriptionFields(DescriptionFields):
    """Shared name and optional description fields for agent DTOs."""

    __slots__ = ()

    name: str


@dataclass(frozen=True, kw_only=True)
class StepDescriptionPauseFields(DescriptionFields):
    """Shared optional description and debug-pause toggle for step DTOs."""

    debug_pause: bool = False


@dataclass(frozen=True, kw_only=True)
class NamedStepDescriptorFields(NamedDescriptionFields, StepDescriptionPauseFields):
    """Shared name, description, and debug-pause toggle for declared pipeline steps."""


@dataclass(frozen=True, kw_only=True)
class EnabledStepOptionsFields(StepDescriptionPauseFields):
    """Shared enabled flag alongside description and debug-pause options."""

    enabled: bool = True


class FromCliFieldsAgentCliRequest(AgentCliRequest):
    """Agent CLI request whose CLI constructor is ``from_cli_fields``."""

    @classmethod
    def agent_cli_factory(cls):
        return cls.from_cli_fields
