"""Generic artifact dependency and lineage relations for ArrayPipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from arraypipe.artifacts.kinds import ArtifactType
from arraypipe.artifacts.plans import ArtifactInputPlan, ArtifactOutputPlan, ArtifactPlan, ArtifactSpecRef
from arraypipe.axes.component_group_scope import ComponentGroupScope
from arraypipe.dataset_sources.discovery import domain_registry_config
from arraypipe.registry import KeyedAutoRegistry


@dataclass(frozen=True)
class ArtifactSpecRelation(KeyedAutoRegistry, registry_key="relation_key"):
    """Declare a semantic dependency on one source artifact.

    Specialized relations add projection or materialization behavior; the root
    relation preserves dependency provenance without changing runtime scope.
    """

    __registry_config__ = domain_registry_config(
        key_attribute="relation_key",
        registry_name="artifact_spec_relations",
        discovery_package="arraypipe.array_artifacts",
    )
    relation_key: ClassVar[str | None] = None
    source_plan_type: ClassVar[type[ArtifactPlan]] = ArtifactPlan
    """The plan role the source artifact must be declared in."""
    source_artifact_type: ClassVar[type[ArtifactType]] = ArtifactType
    """The kind the source artifact must be."""
    target_plan_type: ClassVar[type[ArtifactPlan]] = ArtifactOutputPlan
    """The plan role of the declarations that may carry this relation
    (``ArtifactPlan`` itself: every role)."""
    target_artifact_type: ClassVar[type[ArtifactType]] = ArtifactType
    """The kind of the declarations that may carry this relation."""

    source: ArtifactSpecRef

    def __post_init__(self) -> None:
        self.require_source()

    def require_source(self) -> None:
        """Require the source this relation class declares."""
        if issubclass(self.source.plan_type, self.source_plan_type) and issubclass(
            self.source.artifact_type, self.source_artifact_type
        ):
            return
        raise ValueError(
            f"{type(self).__name__} requires an {self.source_plan_type.__name__} source "
            f"of kind {self.source_artifact_type.__name__}, got {self.source!r}."
        )

    def require_target_spec(self, spec: object) -> None:
        actual_plan_type = spec.require_plan_type()
        if not issubclass(actual_plan_type, self.target_plan_type):
            raise ValueError(
                f"{type(self).__name__} requires target plan role "
                f"{self.target_plan_type.plan_role}, got {actual_plan_type.plan_role}."
            )
        if issubclass(spec.artifact_type, self.target_artifact_type):
            return
        raise ValueError(
            f"{type(self).__name__} requires target artifact type "
            f"{self.target_artifact_type.__name__}, got {spec.artifact_type.value}."
        )

    def bind_target_spec(self, spec: object) -> ArtifactSpecRelation:
        """Bind target-owned relation state before validating the declaration."""

        del spec
        return self

    def group_scope_source(self) -> ArtifactSpecRef | None:
        """Return the source whose component group this relation propagates."""

        return None

    def materialization_source(self) -> ArtifactSpecRef | None:
        """Return the source whose identity names materialized output files."""

        return None

    def source_context_source(self) -> ArtifactSpecRef | None:
        """Return the source whose runtime context belongs to the target artifact."""

        return None

    def source_stack_scope_source(self) -> ArtifactSpecRef | None:
        """Return the source whose complete runtime stack the target preserves."""

        return None

    def measurement_subject(self) -> object | None:
        """Return the exact measurement subject declared by this relation."""

        return None

    def object_subject_binding(self) -> object | None:
        """Return the target-local identity bound to one object subject."""

        return None

    def stack_broadcast_source(self) -> ArtifactSpecRef | None:
        """Return the source whose runtime stack may broadcast this input."""

        return None

    def replacement_primary_source(self) -> ArtifactSpecRef | None:
        """Return the primary object source replaced by this output, if any."""

        return None

    def input_producer_selection_scope(
        self, producer_scope: ComponentGroupScope
    ) -> ComponentGroupScope | None:
        """Return an explicitly declared producer domain for an input edge."""

        del producer_scope
        return None

    def dependency_refs(self) -> tuple[ArtifactSpecRef, ...]:
        """Return every artifact that must exist before the relation target."""

        return (self.source,)

    def for_plan_type(
        self,
        plan_type: type[ArtifactPlan],
    ) -> ArtifactSpecRelation | None:
        """Return this relation under another plan role, if it applies there."""

        if issubclass(plan_type, self.target_plan_type):
            return self
        return None

    def collect_into(self, collector: object) -> None:
        """Register this relation into a module-specific output relation collector."""
        del collector


@dataclass(frozen=True)
class ArtifactSidecarSourceRelation(ArtifactSpecRelation):
    """Declare the primary artifact whose identity selects one sidecar."""

    relation_key: ClassVar[str] = "artifact_sidecar_source"

    def bind_target_spec(self, spec: object) -> ArtifactSpecRelation:
        if spec.declares_sidecar():
            return self
        raise ValueError(f"{type(self).__name__} requires an artifact sidecar target.")


@dataclass(frozen=True)
class ArtifactSourceContextSourceRelation(ArtifactSpecRelation):
    """Target artifact preserves runtime source context from a declared source."""

    def source_context_source(self) -> ArtifactSpecRef:
        """Return the artifact that supplies the target's runtime context."""

        return self.source


class GroupScopeSourceMixin:
    """Shared group_scope_source declarations."""

    def group_scope_source(self) -> ArtifactSpecRef:
        return self.source


@dataclass(frozen=True)
class ArtifactGroupScopeSourceRelation(
    GroupScopeSourceMixin,
    ArtifactSourceContextSourceRelation,
):
    """Target artifact inherits group scope from a declared source artifact."""


@dataclass(frozen=True)
class GroupLineageSourceRelation(ArtifactGroupScopeSourceRelation):
    """Target artifact inherits grouping from a declared source artifact."""

    relation_key: ClassVar[str] = "group_lineage_source"


@dataclass(frozen=True)
class SourceStackLineageSourceRelation(GroupLineageSourceRelation):
    """Target artifact preserves source-stack compatibility with a source artifact."""

    relation_key: ClassVar[str] = "source_stack_lineage_source"

    def source_stack_scope_source(self) -> ArtifactSpecRef:
        """Return the source whose complete runtime stack is preserved."""

        return self.source


@dataclass(frozen=True)
class InputGroupLineageSourceRelation(ArtifactGroupScopeSourceRelation):
    """Input artifact inherits invocation grouping from a declared input source."""

    relation_key: ClassVar[str] = "input_group_lineage_source"
    target_plan_type = ArtifactInputPlan


@dataclass(frozen=True)
class AssembledStackGroupLineageSourceRelation(
    GroupScopeSourceMixin,
    ArtifactSpecRelation,
):
    """Declare one contributor to an assembled stack output's group scope.

    The runtime projected-image payload owns exact source-plane context. This
    relation therefore carries grouping only; it does not manufacture a single
    source-context owner for an output assembled from multiple image inputs.
    """

    relation_key: ClassVar[str] = "assembled_stack_group_lineage_source"
