"""Output finalization for FunctionStep execution."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TypeVar


from arraypipe.context.processing_context import ExecutingContext
from arraypipe.context.step_execution_observation import StepExecutionObservation
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.payload.runtime_profile import RuntimeProfileLogger
from arraypipe.array_steps.function_artifact_materialization import ArtifactMaterializationTargetPlan
from arraypipe.array_steps.function_io import save_materialized_data
from arraypipe.array_steps.function_output_manifest import step_output_manifest
from arraypipe.array_steps.metadata_targets import WorkspaceMetadataTarget
from arraypipe.array_steps.stream_output_batch import StreamOutputsAuthority
from polystore.constants import Backend


logger = logging.getLogger(__name__)


def finalize_function_step_outputs(
    context: ExecutingContext,
    plan: CompiledStepPlan,
) -> StepExecutionObservation:
    """Save and publish one step's actual outputs before releasing their payloads."""
    if not RuntimeProfileLogger.enabled():
        _write_memory_outputs(context, plan)
        _write_materialized_images(context, plan)
        StreamOutputsAuthority.stream_outputs(context, plan)
        materializations = ArtifactMaterializationTargetPlan.materialize(context, plan)
        projection_entries = WorkspaceMetadataTarget.observe_for_step(
            context, plan, artifact_materializations=materializations
        )
    else:
        _profile_finalization_phase(
            "finalize_memory_outputs",
            lambda: _write_memory_outputs(context, plan),
            plan,
        )
        _profile_finalization_phase(
            "finalize_materialized_images",
            lambda: _write_materialized_images(context, plan),
            plan,
        )
        _profile_finalization_phase(
            "finalize_stream_outputs",
            lambda: StreamOutputsAuthority.stream_outputs(context, plan),
            plan,
        )
        materializations = _profile_finalization_phase(
            "finalize_runtime_artifacts",
            lambda: ArtifactMaterializationTargetPlan.materialize(context, plan),
            plan,
        )
        projection_entries = _profile_finalization_phase(
            "finalize_workspace_metadata",
            lambda: WorkspaceMetadataTarget.observe_for_step(
                context, plan, artifact_materializations=materializations
            ),
            plan,
        )
    return replace(
        StepExecutionObservation.combine(
            item.observation(plan, context) for item in materializations
        ),
        source_projection_entries_by_target={target: entry for target, entry in projection_entries.items()},
    )


_FinalizationResult = TypeVar("_FinalizationResult")


def _profile_finalization_phase(
    label: str,
    operation: Callable[[], _FinalizationResult],
    plan: CompiledStepPlan,
) -> _FinalizationResult:
    started_at = time.perf_counter()
    result = operation()
    RuntimeProfileLogger.log(
        logger,
        label,
        time.perf_counter() - started_at,
        step=plan.step_index,
        step_name=plan.step_name,
        axis_id=plan.axis_id,
    )
    return result


def _write_manifest_images(
    context: ExecutingContext,
    plan: CompiledStepPlan,
    output_dir: Path,
    backend: str,
) -> int:
    """Persist memory-backed step image outputs to one storage destination."""
    produced_outputs = step_output_manifest(context, plan).image_records()
    if not produced_outputs:
        return 0
    filemanager = context.require_filemanager()
    memory_paths = [record.memory_path(plan) for record in produced_outputs]
    memory_data = filemanager.load_batch(
        memory_paths,
        Backend.MEMORY.value,
    )
    output_paths = [record.path_under(output_dir) for record in produced_outputs]
    filemanager.ensure_directory(output_dir, backend)
    save_materialized_data(
        filemanager,
        memory_data,
        output_paths,
        backend,
        plan.zarr_config,
        context,
        plan.axis_id,
        output_identities=produced_outputs,
    )
    return len(output_paths)


def _write_memory_outputs(
    context: ExecutingContext,
    plan: CompiledStepPlan,
) -> None:
    write_backend = plan.require_write_backend()
    if write_backend == Backend.MEMORY.value:
        return
    _write_manifest_images(context, plan, plan.require_output_dir(), write_backend)


def _write_materialized_images(
    context: ExecutingContext,
    plan: CompiledStepPlan,
) -> None:
    materialized_output = plan.materialized_output
    if materialized_output is None:
        return
    written = _write_manifest_images(
        context,
        plan,
        materialized_output.output_dir,
        materialized_output.backend,
    )
    if written:
        logger.info(
            "Materialized %s files to %s",
            written,
            materialized_output.output_dir,
        )
