"""Framework-neutral pipeline scope identity under one dataset scope."""

from __future__ import annotations

import re
from dataclasses import dataclass

from objectstate import ScopeKey

PIPELINE_SCOPE_SEGMENT = "pipeline"
PIPELINE_SCOPE_PATTERN = re.compile(
    rf"^.+{re.escape(ScopeKey.SEPARATOR)}{re.escape(PIPELINE_SCOPE_SEGMENT)}$"
)


@dataclass(frozen=True, slots=True)
class DatasetScopedIdentity:
    """ObjectState scope carrying its own scope id and owning dataset scope."""

    scope_id: str
    dataset_scope: str


@dataclass(frozen=True, slots=True)
class PipelineScopeIdentity(DatasetScopedIdentity):
    """ObjectState scope for the pipeline under one dataset scope."""

    @classmethod
    def from_dataset_scope(cls, dataset_scope: str) -> PipelineScopeIdentity:
        if not dataset_scope:
            raise ValueError("Pipeline scope requires a non-empty dataset scope.")
        return cls(
            scope_id=ScopeKey(dataset_scope).child(PIPELINE_SCOPE_SEGMENT),
            dataset_scope=dataset_scope,
        )

    @classmethod
    def from_scope_id(cls, scope_id: str) -> PipelineScopeIdentity:
        if not cls.matches(scope_id):
            raise ValueError(f"Invalid pipeline scope id: {scope_id!r}")
        return cls(scope_id=scope_id, dataset_scope=ScopeKey(scope_id).parent)

    @classmethod
    def matches(cls, scope_id: str) -> bool:
        return PIPELINE_SCOPE_PATTERN.fullmatch(scope_id) is not None

    @classmethod
    def handler_pattern(cls) -> str:
        return PIPELINE_SCOPE_PATTERN.pattern
