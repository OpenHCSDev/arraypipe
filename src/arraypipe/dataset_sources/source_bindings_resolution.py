"""Source-binding normalization, discovery filtering, metadata coercion, and plan compilation mixin."""

from __future__ import annotations

from typing import Protocol


from arraypipe.artifacts.specs import ArtifactSpecCollection


class _StepInputDependencyLike(Protocol):
    def uses_pipeline_start_anchors(self) -> bool: ...


class _SourceBindingContractLike(Protocol):
    @property
    def accepts_implicit_main_flow_input(self) -> bool: ...

    @property
    def artifact_inputs(self) -> ArtifactSpecCollection: ...


