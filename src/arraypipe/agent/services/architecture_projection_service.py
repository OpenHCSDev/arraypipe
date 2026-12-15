"""Read-only architecture projection backed by real application symbols."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from difflib import get_close_matches
from os.path import relpath
from pathlib import Path
from typing import ClassVar, TypeAlias, cast

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.exceptions import AgentErrorHintAgentFacingErrorMixin
from arraypipe.application import Application
from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.config import pipeline_config
from arraypipe.array_callable.pycodify_formatters import FunctionStepFormatter
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient
from arraypipe.runtime.zmq.zmq_execution_signature import ZMQExecutionRequestPayload
from arraypipe.runtime.zmq.zmq_execution_submission import PipelineExecutionSubmission
from arraypipe.array_steps.function_step import FunctionStep
from metaclass_registry import AutoRegisterMeta

from arraypipe.agent.dto.architecture import (
    ArchitectureTopic,
    ArchitectureTopicPage,
    ArchitectureTopicSummary,
    InternalApiSymbol,
    InternalApiSymbolIdentity,
)

InspectableSymbol: TypeAlias = Callable | type


@dataclass(frozen=True)
class InternalApiSymbolSpec(InternalApiSymbolIdentity):
    symbol: InspectableSymbol
    source_symbol: InspectableSymbol | None = None

    def project(self, repo_root: Path) -> InternalApiSymbol:
        source_location = _source_location(self.symbol_source_authority(), repo_root)
        return InternalApiSymbol(
            symbol_id=self.symbol_id,
            title=self.title,
            role=self.role,
            import_path=_import_path(self.symbol),
            symbol_kind=_symbol_kind(self.symbol),
            signature=_signature(self.symbol),
            doc_summary=_doc_summary(self.symbol),
            source_path=source_location.source_path,
            line_number=source_location.line_number,
        )

    def symbol_source_authority(self) -> InspectableSymbol:
        return self.source_symbol or self.symbol


class ArchitectureTopicProjection(ABC, metaclass=AutoRegisterMeta):
    """Nominal owner for one source-backed architecture topic."""

    __registry_key__ = "topic_id"
    __skip_if_no_key__ = True
    __registry__: ClassVar[dict[str, type[ArchitectureTopicProjection]]]

    topic_id: ClassVar[str | None] = None
    title: ClassVar[str]
    summary: ClassVar[str]
    concepts_text: ClassVar[tuple[str, ...]] = ()
    application_translation_notes_text: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def projection_types(cls) -> tuple[type[ArchitectureTopicProjection], ...]:
        return tuple(cls.__registry__.values())

    @classmethod
    def projection_instances(cls) -> tuple[ArchitectureTopicProjection, ...]:
        return tuple(projection_type() for projection_type in cls.projection_types())

    @classmethod
    def for_topic_id(cls, topic_id: str) -> ArchitectureTopicProjection:
        normalized = topic_id.casefold()
        for projection in cls.projection_instances():
            if normalized == projection.required_topic_id().casefold():
                return projection
        known = ", ".join(
            projection.required_topic_id() for projection in cls.projection_instances()
        )
        raise ValueError(
            f"Unknown architecture topic {topic_id!r}. Known topics: {known}"
        )

    def summary_dto(self) -> ArchitectureTopicSummary:
        return ArchitectureTopicSummary(
            topic_id=self.required_topic_id(),
            title=self.title,
            summary=self.summary,
        )

    def topic(self, repo_root: Path) -> ArchitectureTopic:
        return ArchitectureTopic(
            schema_version=SCHEMA_VERSION,
            topic_id=self.required_topic_id(),
            title=self.title,
            summary=self.summary,
            concepts=self.concepts_text,
            application_translation_notes=self.application_translation_notes_text,
            internal_symbols=tuple(
                spec.project(repo_root) for spec in self.symbol_specs()
            ),
        )

    def required_topic_id(self) -> str:
        if self.topic_id is None:
            raise ValueError(f"{type(self).__name__} is missing topic_id")
        return self.topic_id

    @abstractmethod
    def symbol_specs(self) -> tuple[InternalApiSymbolSpec, ...]:
        raise NotImplementedError


class PipelineModelArchitectureTopic(ArchitectureTopicProjection):
    topic_id = "pipeline_model"
    title = "Pipeline model"
    summary = (
        "How Arraypipe represents user work as FunctionStep declarations, lazy "
        "configuration, and rendered reviewable source."
    )
    concepts_text = (
        "FunctionStep is the declaration object agents should reason about; MCP drafts FunctionStepSpec DTOs and only later resolves them into FunctionStep objects.",
        "GlobalPipelineConfig owns session defaults; PipelineConfig represents per-pipeline lazy overrides without materializing inherited defaults.",
        "FunctionStepTransportAuthority normalizes callable identity before serialization, compile, or process-boundary transport.",
        "Rendered Python is a review/export artifact, not the canonical MCP state.",
    )

    def symbol_specs(self) -> tuple[InternalApiSymbolSpec, ...]:
        return (
            InternalApiSymbolSpec(
                "core.FunctionStep",
                FunctionStep.__name__,
                "Pipeline declaration authority for one processing step.",
                FunctionStep,
            ),
            InternalApiSymbolSpec(
                "core.GlobalPipelineConfig",
                pipeline_config.GlobalPipelineConfig.__name__,
                "Session-wide default configuration authority.",
                pipeline_config.GlobalPipelineConfig,
            ),
            InternalApiSymbolSpec(
                "core.PipelineConfig",
                pipeline_config.PipelineConfig.__name__,
                "Per-pipeline lazy override configuration authority.",
                pipeline_config.PipelineConfig,
                pipeline_config.GlobalPipelineConfig,
            ),
            InternalApiSymbolSpec(
                "core.FunctionStepTransportAuthority",
                FunctionStepTransportAuthority.__name__,
                "Canonical callable normalization before source/process transport.",
                FunctionStepTransportAuthority,
            ),
            InternalApiSymbolSpec(
                "serialization.FunctionStepFormatter",
                FunctionStepFormatter.__name__,
                "Python source rendering authority for FunctionStep declarations.",
                FunctionStepFormatter,
            ),
        )


class ExecutionRuntimeArchitectureTopic(ArchitectureTopicProjection):
    topic_id = "execution_runtime"
    title = "Compile and execution runtime"
    summary = (
        "How authored pipelines become normalized execution submissions without "
        "exposing live orchestrator objects."
    )
    concepts_text = (
        "MCP should create draft refs and submissions, not expose live PipelineOrchestrator methods.",
        "ZMQ execution payloads are the process boundary authority for compile and run requests.",
        "PipelineExecutionSubmission is the client-side nominal payload; ZMQExecutionRequestPayload is the server-side normalized request.",
    )

    def symbol_specs(self) -> tuple[InternalApiSymbolSpec, ...]:

        return (
            InternalApiSymbolSpec(
                "core.PipelineOrchestrator",
                PipelineOrchestrator.__name__,
                "Core compile/execution coordinator; exposed to agents only through handles.",
                PipelineOrchestrator,
            ),
            InternalApiSymbolSpec(
                "core.FunctionStepTransportAuthority",
                FunctionStepTransportAuthority.__name__,
                "Normalizes pipeline definitions before execution transport.",
                FunctionStepTransportAuthority,
            ),
            InternalApiSymbolSpec(
                "runtime.PipelineExecutionSubmission",
                PipelineExecutionSubmission.__name__,
                "Client-side nominal ZMQ execution payload.",
                PipelineExecutionSubmission,
            ),
            InternalApiSymbolSpec(
                "runtime.ZMQExecutionRequestPayload",
                ZMQExecutionRequestPayload.__name__,
                "Server-side normalized execution request payload.",
                ZMQExecutionRequestPayload,
            ),
            InternalApiSymbolSpec(
                "runtime.ZMQExecutionClient",
                ZMQExecutionClient.__name__,
                "ZMQ client for compile/run submissions.",
                ZMQExecutionClient,
            ),
        )


class ArchitectureProjectionService:
    """Expose architecture facts without exposing live internal method calls."""

    def __init__(self, repo_root: Path | None = None) -> None:
        application = cast(type[Application], Application.active())
        self._repo_root = (
            repo_root or application.import_authority().current().import_root
        ).resolve()

    def list_topics(self) -> ArchitectureTopicPage:
        return ArchitectureTopicPage(
            schema_version=SCHEMA_VERSION,
            topics=tuple(
                projection.summary_dto()
                for projection in ArchitectureTopicProjection.projection_instances()
            ),
        )

    def explain_topic(self, topic_id: str) -> ArchitectureTopic:
        projection = ArchitectureTopicProjection.for_topic_id(topic_id)
        return projection.topic(self._repo_root)

    def describe_internal_symbol(self, symbol_id: str) -> InternalApiSymbol:
        curated_specs: list[tuple[str, InternalApiSymbolSpec]] = []
        for projection in ArchitectureTopicProjection.projection_instances():
            for spec in projection.symbol_specs():
                curated_specs.append((projection.required_topic_id(), spec))
                if spec.symbol_id == symbol_id:
                    return spec.project(self._repo_root)
        raise ArchitectureSymbolNotCuratedError(
            symbol_id,
            tuple(curated_specs),
        )


class ArchitectureSymbolNotCuratedError(
    AgentErrorHintAgentFacingErrorMixin,
    ValueError,
):
    """A requested identifier is absent from the curated architecture surface."""

    agent_error_code = "architecture_symbol_not_curated"

    def __init__(
        self,
        symbol_id: str,
        curated_specs: tuple[tuple[str, InternalApiSymbolSpec], ...],
    ) -> None:
        topic_by_symbol_id = {
            spec.symbol_id: topic_id for topic_id, spec in curated_specs
        }
        closest_ids = get_close_matches(
            symbol_id,
            tuple(topic_by_symbol_id),
            n=3,
            cutoff=0.55,
        )
        suggestion = ""
        if closest_ids:
            formatted = ", ".join(
                f"{candidate!r} (topic_id={topic_by_symbol_id[candidate]!r})"
                for candidate in closest_ids
            )
            suggestion = f" Closest curated symbol_id(s): {formatted}."
        application = cast(type[Application], Application.active())
        self._agent_error_hint = (
            f"Call {application.qualified_name('list_architecture_topics')} to discover "
            "the curated topics, then call "
            f"{application.qualified_name('explain_architecture')} with a returned "
            f"topic_id to inspect its symbol_ids.{suggestion}"
        )
        super().__init__(
            f"{symbol_id!r} is not a symbol_id in {application.display_name}'s curated "
            "architecture namespace. Arbitrary Python import paths are not accepted."
        )


@dataclass(frozen=True)
class SourceLocation:
    source_path: str
    line_number: int


def _source_location(symbol: InspectableSymbol, repo_root: Path) -> SourceLocation:
    path = inspect.getsourcefile(symbol)
    if path is None:
        raise ValueError(
            f"Architecture symbol has no source file: {_import_path(symbol)}"
        )
    _lines, line_number = inspect.getsourcelines(symbol)
    return SourceLocation(
        source_path=_repo_relative_path(Path(path), repo_root),
        line_number=line_number,
    )


def _repo_relative_path(path: Path, repo_root: Path) -> str:
    return Path(relpath(path.resolve(), repo_root)).as_posix()


def _import_path(symbol: InspectableSymbol) -> str:
    return f"{symbol.__module__}.{symbol.__qualname__}"


def _symbol_kind(symbol: InspectableSymbol) -> str:
    if inspect.isclass(symbol):
        return "class"
    if inspect.isfunction(symbol):
        return "function"
    return "callable"


def _signature(symbol: InspectableSymbol) -> str:
    return str(inspect.signature(symbol))


def _doc_summary(symbol: InspectableSymbol) -> str | None:
    doc = inspect.getdoc(symbol)
    if doc is None:
        return None
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None
