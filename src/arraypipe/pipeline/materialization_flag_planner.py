"""
Materialization flag planner for pipeline compilation.

This module provides the MaterializationFlagPlanner class, which is responsible for
determining materialization flags and backend selection for each step in a pipeline.
"""
from __future__ import annotations


import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.payload.vfs_protocol import FileManagerLike
from polystore.constants import Backend


logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class DatasetInputSourceFields:
    """Shared initialized input directory and dataset source handler fields."""

    input_dir: Path
    source_handler: DatasetSource


@dataclass(frozen=True, kw_only=True)
class MaterializationFlagPlanner(DatasetInputSourceFields):
    """Admit source backend and persistence policy for one compilation submission."""

    pipeline_config: GlobalPipelineConfig
    filemanager: FileManagerLike
    available_axis_values: Sequence[str]
    _primary_backend: str | None = field(default=None, init=False, repr=False)
    _materialization_axes: frozenset[str] | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        path_config = self.pipeline_config.path_planning_config
        object.__setattr__(
            self, "available_axis_values", tuple(self.available_axis_values)
        )
        object.__setattr__(
            self,
            "_materialization_axes",
            (
                None
                if not path_config.has_partition_filter
                else frozenset(
                    path_config.resolve_values(
                        [str(value) for value in self.available_axis_values]
                    )
                )
            ),
        )

    def resolve_backend(self, declaration: Backend) -> str:
        """Resolve explicit declarations directly and admit AUTO once per submission."""
        if declaration.value != Backend.AUTO.value:
            return declaration.value
        if self._primary_backend is None:
            object.__setattr__(
                self,
                "_primary_backend",
                self.source_handler.get_primary_backend(
                    self.input_dir, self.filemanager
                ),
            )
        return self._primary_backend

    def prepare_pipeline_flags(
        self,
        context: ProcessingContext,
        pipeline_definition: Sequence[AbstractStep],
    ) -> None:
        """Derive axis-specific flags from admitted source and persistence policy."""
        vfs_config = self.pipeline_config.vfs_config
        step_plans = context.step_plans
        materializes_main_flow_axis = (
            self._materialization_axes is None
            or str(context.axis_id) in self._materialization_axes
        )
        last_main_flow_materialization_step = self._last_main_flow_materialization_step(
            step_plans,
            len(pipeline_definition),
        )

        intermediate_backend = vfs_config.intermediate_backend.backend.value

        for i, step in enumerate(pipeline_definition):
            step_plan = step_plans[i]
            step_plan.main_flow_axis_persistence_enabled = materializes_main_flow_axis
            if i == 0:
                step_plan.read_backend = self.resolve_backend(
                    vfs_config.read_backend.backend
                )
            elif step_plan.missing_read_backend:
                step.processing_config.input_source.assign_missing_read_backend(
                    step_plan,
                    first_step_plan=step_plans[0],
                    zarr_backend=Backend.ZARR.value,
                    memory_backend=intermediate_backend,
                )

            if materializes_main_flow_axis and (
                step_plan.has_zarr_config
                or i == last_main_flow_materialization_step
            ):
                step_plan.write_backend = self.resolve_backend(
                    vfs_config.materialization_backend.backend,
                )
            else:
                step_plan.write_backend = intermediate_backend

            step_plan.apply_materialized_output_backend(
                self.resolve_backend(vfs_config.materialization_backend.backend),
            )

        if not materializes_main_flow_axis:
            logger.info(
                "Path-planning filter keeps axis %s runtime-only; automatic "
                "main-flow output persistence is disabled for this axis.",
                context.axis_id,
            )

    @staticmethod
    def _last_main_flow_materialization_step(step_plans, step_count: int) -> int | None:
        """Return the last step index whose outputs should seed the output dataset."""
        for step_index in range(step_count - 1, -1, -1):
            if MaterializationFlagPlanner._step_materializes_main_flow(
                step_plans[step_index]
            ):
                return step_index
        return None

    @staticmethod
    def _step_materializes_main_flow(step_plan) -> bool:
        """Return whether automatic final materialization should flush main-flow outputs."""
        if not step_plan.artifact_outputs:
            return (
                AxisFamily.active().payload_spatial_rank > 0
                and not step_plan.preserves_input_main_flow()
            )
        return any(
            output.artifact_type.participates_in_main_flow_output
            and output.has_materialization()
            for output in step_plan.artifact_outputs.values()
        )
