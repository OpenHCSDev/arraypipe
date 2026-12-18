"""Payload base shared by every artifact kind.

Artifacts are named, non-primary-image values produced or consumed by function
invocations. This module owns what a payload is independently of its kind: its
generic shape, its declared name, and the materialization metadata it may carry.
"""
from __future__ import annotations


from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from arraypipe.registry import KeyedAutoRegistry

PreviewT = TypeVar("PreviewT")
RecordT = TypeVar("RecordT")




class PayloadShape(KeyedAutoRegistry, registry_key="name"):
    """Generic runtime payload shape required by an artifact kind."""

    name: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def accepts(cls, value: object) -> bool:
        """Return whether a runtime value has this shape."""

    @classmethod
    def table_export_records(cls, records: tuple[RecordT, ...]) -> tuple[RecordT, ...]:
        """Non-table payloads do not contribute table export records."""
        return ()


class AnyPayloadShape(PayloadShape):
    name = "any"

    @classmethod
    def accepts(cls, value: object) -> bool:
        del value
        return True


class MappingPayloadShape(PayloadShape):
    name = "mapping"

    @classmethod
    def accepts(cls, value: object) -> bool:
        return isinstance(value, Mapping)


class NamedArtifactPayload:
    """Nominal payload whose declared name must match its compiled artifact."""

    __slots__ = ()
    name: str

    def require_name(self) -> None:
        """Require a nonempty declared name."""

        if not self.name:
            raise ValueError(f"{type(self).__name__}.name cannot be empty.")

    def validate_artifact_name(self, expected_name: str) -> None:
        """Require a nonempty name equal to its compiled artifact's name."""

        self.require_name()
        if self.name != expected_name:
            raise ValueError(
                f"Runtime payload name {self.name!r} does not match planned "
                f"artifact {expected_name!r}."
            )


class ArtifactMaterializationPayload(ABC):
    """Nominal marker for rich artifact materialization metadata."""

    @abstractmethod
    def participates_in_runtime_export_observation(self) -> bool:
        """Return whether this materialization is a pipeline-declared export."""

    @abstractmethod
    def participates_in_persistent_materialization(self) -> bool:
        """Return whether this materialization writes to persistent targets."""

    @abstractmethod
    def uses_source_identity_filename(self) -> bool:
        """Return whether this materialization names files by source identity."""

    @abstractmethod
    def filename_qualifier(self, output_plan: ArtifactOutputPlan) -> str | None:
        """Derive the output role required by this materialization purpose."""

    def filename_identity_for_output(
        self,
        identity: FunctionOutputIdentity,
        output_plan: ArtifactOutputPlan,
    ) -> FunctionOutputIdentity:
        """Apply a declared role through the shared filename identity algorithm."""
        qualifier = self.filename_qualifier(output_plan)
        return (
            identity
            if qualifier is None
            else identity.with_filename_qualifier(qualifier)
        )

    def planned_preview(
        self,
        *,
        context,
        plan,
        output_key: str,
        output_plan,
        build_path_preview,
        preview_cls: Callable[..., PreviewT],
    ) -> PreviewT | None:
        """Return compile-time candidate output paths when explicitly materialized."""
        del context, plan, output_key, output_plan, build_path_preview, preview_cls
        return None

    @abstractmethod
    def observed_runtime_export_contents(
        self,
        contents: Iterable[tuple[Path, str]],
    ) -> tuple[tuple[Path, Path, str], ...]:
        """Project `(output_dir, output_path, text)` entries when exported at runtime."""

    @abstractmethod
    def for_participates_in_runtime_export_observation_from_output_specs(self, spec):
        """Answer participates_in_runtime_export_observation branch for RuntimeExportExpectation.from_output_specs."""

    @abstractmethod
    def for_participates_in_runtime_export_observation_observation(self, outputs):
        """Answer participates_in_runtime_export_observation branch for MaterializedRuntimeArtifact.observation."""

    @abstractmethod
    def for_participates_in_runtime_export_observation_post_init(self, spec) -> None:
        """Answer participates_in_runtime_export_observation branch for RuntimeExportExpectation.__post_init__."""

    @abstractmethod
    def for_participates_in_runtime_export_observation_reused_observation(self, outputs):
        """Answer participates_in_runtime_export_observation branch for RuntimeArtifactMaterialization.reused_observation."""

    def for_participates_in_persistent_materialization_backend_kwargs(self, persistent_backend_kwargs):
        """Answer participates_in_persistent_materialization branch for ArtifactMaterializationTargetPlan.backend_kwargs."""
        return persistent_backend_kwargs

    def for_participates_in_persistent_materialization_materialize_outputs(self, persistent_backend_kwargs):
        """Answer participates_in_persistent_materialization branch for ArtifactMaterializationTargetPlan.materialize_outputs."""
        return persistent_backend_kwargs

    def for_participates_in_persistent_materialization_reused_observation(self, owner, outputs, backend, RuntimeArtifactAddress, RuntimeArtifactLocation):
        """Answer participates_in_persistent_materialization branch for RuntimeArtifactMaterialization.reused_observation."""
        return {RuntimeArtifactAddress.from_record(owner.record): tuple((RuntimeArtifactLocation(path=output.path, backend=backend) for output in outputs))}



    @classmethod
    def require(
        cls,
        value: ArtifactMaterializationPayload,
        *,
        key: str,
    ) -> ArtifactMaterializationPayload:
        """Validate a materialization payload declared for an artifact output."""
        if not isinstance(value, cls):
            raise ValueError(
                "Materialization spec must be an ArtifactMaterializationPayload or None. "
                f"Got {type(value)} for key '{key}'."
            )
        return value
@dataclass(kw_only=True)
class NamedSourceImageArtifactFields:
    """Shared artifact name and optional source-image qualification on mutable payloads."""

    name: str
    source_image_name: str | None = None


@dataclass(frozen=True)
class NoMainFlowOutput:
    """Nominal return value for invocations that record artifacts only."""

    _instance: ClassVar[NoMainFlowOutput | None] = None

    def __new__(cls) -> NoMainFlowOutput:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


NO_MAIN_FLOW_OUTPUT = NoMainFlowOutput()


class SlicedArtifactPayload(ABC):
    """Nominal protocol for payloads that store or project values per runtime slice."""

    def stored_slices(self) -> tuple[object, ...]:
        """Return each nominal runtime payload stored inside this value."""
        return (self,)

    def unwrap_aligned_runtime_values(self, artifact_type: Any) -> object:
        """Unwrap runtime values carried per aligned slice for ``artifact_type``."""
        del artifact_type
        return self

    def normalize_output_plan_payload(
        self,
        kind: Any,
        plan: Any,
        *,
        axis_id: str,
    ) -> object:
        """Normalize this payload for ``plan`` and ``kind`` on ``axis_id``."""
        del kind, plan, axis_id
        return self

    @classmethod
    def stored_slices_of(cls, value: object) -> tuple[object, ...]:
        """Return stored slices when ``value`` is slice-structured, else ``(value,)``."""
        return value.stored_slices() if isinstance(value, cls) else (value,)

    @classmethod
    def unwrap_aligned_of(cls, value: object, artifact_type: Any) -> object:
        """Unwrap aligned slices when ``value`` is slice-structured, else ``value``."""
        return (
            value.unwrap_aligned_runtime_values(artifact_type)
            if isinstance(value, cls)
            else value
        )

    @classmethod
    def normalize_for_plan_of(
        cls,
        value: object,
        kind: Any,
        plan: Any,
        *,
        axis_id: str,
    ) -> object:
        """Normalize slice-structured payloads for ``plan``, else return ``value``."""
        return (
            value.normalize_output_plan_payload(kind, plan, axis_id=axis_id)
            if isinstance(value, cls)
            else value
        )
