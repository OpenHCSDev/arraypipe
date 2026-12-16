"""Artifact input and output storage-plan compilation stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from arraypipe.artifacts.plans import (
    ArtifactOutputPlan,
)
from arraypipe.axes.component_group_scope import (
    ComponentGroupScope,
)
from arraypipe.array_pipeline.path_planner_execution_groups import (
    PathPlannerStepDisplayName,
)




@dataclass(frozen=True, slots=True)
class _ProducerArtifactInputPlan:
    """Path-planner projection bound to one producer ArtifactOutputPlan."""

    producer: ArtifactOutputPlan

    @property
    def display_name(self) -> PathPlannerStepDisplayName:
        if self.producer.producer_step_name is not None:
            return self.producer.producer_step_name
        if self.producer.producer_step_index is not None:
            return self.producer.producer_step_index
        return "unknown"

    def paths_by_group(self) -> dict[Optional[str], str]:
        if self.producer.paths_by_group is None:
            return {}
        return dict(self.producer.paths_by_group)

    def input_path(
        self,
        producer_scope: ComponentGroupScope,
        paths_by_group: Mapping[str | None, str],
    ) -> str:
        producer_group = producer_scope.single_key()
        if producer_group is not None:
            return paths_by_group.get(producer_group, self.producer.path)
        return self.producer.path
