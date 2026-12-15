from __future__ import annotations

from dataclasses import dataclass

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_artifact_records import StoredRuntimeValue
from arraypipe.artifact_store.runtime_stores import RuntimeValueStore
from arraypipe.artifacts.plans import ArtifactOutputPlan
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.context.step_execution_observation import StepExecutionObservation
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.materialization.contracts import MaterializationSpec
from arraypipe.array_steps.function_artifact_materialization import RuntimeArtifactMaterialization


@dataclass(frozen=True)
class ArtifactMaterializationPathFields:
    """Shared group key and output stem for planned/summary materialization paths."""

    __slots__ = ()

    group_key: str | None
    shared_output_stem: str


@dataclass(frozen=True)
class PlannedArtifactMaterializationPath(ArtifactMaterializationPathFields):
    """Compile-time preview of paths one materialized artifact group may emit."""

    candidate_paths: tuple[str, ...]


@dataclass(frozen=True)
class PlannedArtifactMaterializationPreview:
    """Compile-time materialization path preview for an explicit artifact spec."""

    filename_uses_source_identity: bool
    paths: tuple[PlannedArtifactMaterializationPath, ...]
    runtime_metadata_can_refine_paths: bool


def runtime_artifact_materializations_from_records(
    plan: CompiledStepPlan,
    context: ExecutingContext,
    records: tuple[StoredRuntimeValue, ...],
) -> tuple[RuntimeArtifactMaterialization, ...]:
    """Derive materializations from one caller-owned runtime observation."""

    materializations: list[RuntimeArtifactMaterialization] = []
    for output_plan in (
        materialized
        for candidate in plan.artifact_outputs.values()
        for materialized in candidate.materialized_plans()
    ):
        output_records = tuple(
            record
            for record in records
            if RuntimeValueStore.address_matches_plan(
                RuntimeArtifactAddress.from_record(record),
                output_plan,
                axis_id=plan.axis_id,
            )
        )
        artifact_type = output_plan.artifact_type
        for record in artifact_type.reduce_materialization_records(
            records=output_records,
            output_plan=output_plan,
        ):
            materializations.append(
                RuntimeArtifactMaterialization.from_record(
                    output_plan=output_plan,
                    record=record,
                    plan=plan,
                    context=context,
                )
            )
    return tuple(materializations)


def preview_reused_step_outputs(
    plan: CompiledStepPlan,
    context: ExecutingContext,
    records: tuple[StoredRuntimeValue, ...],
) -> StepExecutionObservation:
    """Project explicitly reused historical outputs once, independently of new saves."""

    if not plan.runtime_artifact_materialization.persistent_enabled:
        return StepExecutionObservation.empty()
    return StepExecutionObservation.combine(
        item.reused_observation(plan, context)
        for item in runtime_artifact_materializations_from_records(
            plan, context, records
        )
    )


def planned_materialization_preview(
    *,
    context: ExecutingContext,
    plan: CompiledStepPlan,
    output_key: str,
    output_plan: ArtifactOutputPlan,
) -> PlannedArtifactMaterializationPreview | None:
    """Return candidate output paths for an explicitly materialized artifact.

    Runtime payload metadata can still refine source-identity filenames.
    This preview stays deliberately compile-time: it reports candidates from the
    declared MaterializationSpec and the compiled analysis output directory.
    """
    materialization_spec = output_plan.materialization
    if materialization_spec is None:
        return None
    return materialization_spec.planned_preview(
        context=context,
        plan=plan,
        output_key=output_key,
        output_plan=output_plan,
        build_path_preview=_planned_materialization_path,
        preview_cls=PlannedArtifactMaterializationPreview,
    )


def _planned_materialization_path(
    *,
    context: ExecutingContext,
    plan: CompiledStepPlan,
    output_key: str,
    output_plan: ArtifactOutputPlan,
    materialization_spec: MaterializationSpec,
) -> PlannedArtifactMaterializationPath:
    filename, _, _ = RuntimeArtifactMaterialization._analysis_identity(
        output_key,
        plan,
        context,
        output_plan.group_scope.single_key(),
        artifact_path=output_plan.path,
        output_plan=output_plan,
    )
    base_path = str(plan.artifact_analysis_output_dir / filename)
    shared_output_stem = materialization_spec.shared_output_stem(base_path)
    return PlannedArtifactMaterializationPath(
        group_key=output_plan.group_scope.single_key(),
        shared_output_stem=shared_output_stem,
        candidate_paths=materialization_spec.candidate_paths(base_path),
    )
