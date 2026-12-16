"""Per-axis static and sequential-combination execution helpers for worker lanes."""

from __future__ import annotations

from arraypipe.array_steps.function_artifact_materialization_preview import preview_reused_step_outputs
from polystore.base import reset_memory_backend

import logging
from contextlib import ExitStack
from typing import Iterable, List

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_artifact_records import (
    RuntimeArtifactLocation,
    StoredRuntimeValue,
)
from arraypipe.artifacts.plans import ArtifactInputPlan
from arraypipe.context.processing_context import CompiledContext, ExecutingContext
from arraypipe.context.step_execution_observation import StepExecutionObservation
from arraypipe.array_pipeline.step_plan_components import FrameworkDeviceAssignment
from arraypipe.execution.cancellation import (
    ExecutionCancellationSignal,
    ExecutionCancelledError,
)
from arraypipe.execution.execution_control import ExecutionControlRequest
from arraypipe.orchestrator.execution_result import (
    ExecutionCancelled,
    ExecutionControlRequested,
    ExecutionFailed,
    ExecutionResult,
    ExecutionSucceeded,
    MergeAllRuntimeRecords,
    RuntimeContextObservation,
    RuntimeExecutionObservation,
    RuntimeObservationMode,
)
from arraypipe.orchestrator.worker_lanes import (
    TransportAxisContexts,
    WorkerLaneExecutionContext,
)
from arraypipe.progress.runtime_artifacts import RuntimeArtifactProgressPayload
from arraypipe.progress.types import (
    AxisCompletedProgressPhase,
    AxisStartedProgressPhase,
    ProgressContextPayload,
    StartedProgressStatus,
    StepCompletedProgressPhase,
    StepStartedProgressPhase,
    SuccessProgressStatus,
)
from arraypipe.steps.abstract import AbstractStep
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import math
from types import MappingProxyType
from typing import Any
import numpy as np
from arraypipe.measurements.measurement_row_values import is_structural_missing_measurement_cell
from arraypipe.measurements.runtime_measurements import MeasurementTable
from arraypipe.payload.runtime_tabular_values import ColumnarRows
from arraypipe.progress.live_measurements import (
    DEFAULT_LIVE_MEASUREMENT_COLUMN_LIMIT,
    DEFAULT_LIVE_MEASUREMENT_PREVIEW_LIMIT,
    DEFAULT_LIVE_MEASUREMENT_ROW_LIMIT,
    LiveMeasurementProgressPayload,
    LiveMeasurementRowPreview,
    LiveMeasurementTablePreview,
)


logger = logging.getLogger(__name__)


PIPELINE_PROGRESS_STEP_NAME = "pipeline"



MAX_CELL_TEXT_LENGTH = 200

NO_MATERIALIZED_ARTIFACT_LOCATIONS: Mapping[
    RuntimeArtifactAddress,
    tuple[RuntimeArtifactLocation, ...],
] = MappingProxyType({})

def live_measurement_table_preview_from_record(
    record: StoredRuntimeValue,
    *,
    row_limit: int = DEFAULT_LIVE_MEASUREMENT_ROW_LIMIT,
    column_limit: int = DEFAULT_LIVE_MEASUREMENT_COLUMN_LIMIT,
    materialized_locations: Sequence[RuntimeArtifactLocation] = (),
) -> LiveMeasurementTablePreview | None:
    table = record.key.artifact_type.preview_measurement_table(record)
    if table is None:
        return None
    row_preview = _measurement_row_preview(
        table.rows,
        row_limit,
        column_limit,
    )
    all_columns = _ordered_columns(table=table, rows=row_preview.rows)
    columns = all_columns[:column_limit]
    preview_rows = tuple(
        {column: _preview_cell(row.get(column)) for column in columns}
        for row in row_preview.rows
    )
    return LiveMeasurementTablePreview(
        address=RuntimeArtifactAddress.from_record(record),
        columns=columns,
        rows=preview_rows,
        row_count=row_preview.row_count,
        truncated_rows=row_preview.row_count > row_limit,
        truncated_columns=len(all_columns) > len(columns),
        materialized_locations=tuple(materialized_locations),
        object_name=table.subject.object_name,
        source_image_name=table.source_image_name,
    )

def live_measurement_progress_payload_from_records(
    records: Sequence[StoredRuntimeValue],
    *,
    row_limit: int = DEFAULT_LIVE_MEASUREMENT_ROW_LIMIT,
    column_limit: int = DEFAULT_LIVE_MEASUREMENT_COLUMN_LIMIT,
    preview_limit: int = DEFAULT_LIVE_MEASUREMENT_PREVIEW_LIMIT,
    materialized_locations_by_address: Mapping[
        RuntimeArtifactAddress,
        tuple[RuntimeArtifactLocation, ...],
    ] = NO_MATERIALIZED_ARTIFACT_LOCATIONS,
) -> LiveMeasurementProgressPayload | None:
    previews = tuple(
        preview
        for record in records
        for preview in (
            live_measurement_table_preview_from_record(
                record,
                row_limit=row_limit,
                column_limit=column_limit,
                materialized_locations=materialized_locations_by_address.get(
                    RuntimeArtifactAddress.from_record(record),
                    (),
                ),
            ),
        )
        if preview is not None and preview.row_count > 0
    )
    if not previews:
        return None
    return LiveMeasurementProgressPayload(
        previews=previews[:preview_limit],
        preview_count=len(previews),
        truncated_previews=len(previews) > preview_limit,
    )

def _measurement_row_preview(
    rows: object,
    row_limit: int,
    column_limit: int,
) -> LiveMeasurementRowPreview:
    row_limit = max(0, row_limit)
    if isinstance(rows, ColumnarRows):
        return _columnar_row_preview(rows, row_limit, column_limit)
    if isinstance(rows, Mapping):
        return _mapping_columns_to_row_preview(rows, row_limit)
    if not _is_row_sequence(rows):
        return LiveMeasurementRowPreview(
            rows=({"value": rows},) if row_limit else (),
            row_count=1,
        )
    row_count = len(rows)
    return LiveMeasurementRowPreview(
        rows=tuple(_row_mapping(row) for row in rows[:row_limit]),
        row_count=row_count,
    )

def _columnar_row_preview(
    rows: ColumnarRows,
    row_limit: int,
    column_limit: int,
) -> LiveMeasurementRowPreview:
    columns = tuple(str(column) for column in rows.columns)[:column_limit]
    column_values = tuple(
        (column, rows.bounded_column_values(column, row_limit)) for column in columns
    )
    row_count = rows.row_count()
    return LiveMeasurementRowPreview(
        rows=tuple(
            {
                column: value
                for column, values in column_values
                for value in (values[row_index] if row_index < len(values) else None,)
                if not is_structural_missing_measurement_cell(value)
            }
            for row_index in range(min(row_limit, row_count))
        ),
        row_count=row_count,
    )

def _mapping_columns_to_row_preview(
    rows: Mapping[Any, Any],
    row_limit: int,
) -> LiveMeasurementRowPreview:
    columns = {str(column): value for column, value in rows.items()}
    lengths = tuple(len(value) for value in columns.values() if _is_vector(value))
    if not lengths:
        return LiveMeasurementRowPreview(
            rows=(columns,) if row_limit else (),
            row_count=1,
        )
    row_count = max(lengths)
    return LiveMeasurementRowPreview(
        rows=tuple(
            {
                column: (
                    value[row_index]
                    if _is_vector(value) and row_index < len(value)
                    else value
                )
                for column, value in columns.items()
            }
            for row_index in range(min(row_limit, row_count))
        ),
        row_count=row_count,
    )

def _row_mapping(row: Any) -> Mapping[str, Any]:
    if isinstance(row, Mapping):
        return dict(row)
    if is_dataclass(row) and not isinstance(row, type):
        return asdict(row)
    return {"value": row}

def _ordered_columns(
    *,
    table: MeasurementTable,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add_column(column: Any) -> None:
        name = str(column)
        if name not in seen:
            seen.add(name)
            ordered.append(name)

    for field in table.rows.fields:
        add_column(field.name)
    for row in rows:
        for column in row:
            add_column(column)
    return tuple(ordered)

def _preview_cell(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _preview_cell(value.item())
    if isinstance(value, Mapping):
        return {str(key): _preview_cell(item) for key, item in value.items()}
    if _is_row_sequence(value):
        return [_preview_cell(item) for item in value]
    text = repr(value)
    if len(text) > MAX_CELL_TEXT_LENGTH:
        return f"{text[:MAX_CELL_TEXT_LENGTH]}..."
    return text

def _is_row_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    )

def _is_vector(value: Any) -> bool:
    if isinstance(value, Mapping | str | bytes | bytearray):
        return False
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, Sequence)

def _runtime_observation_progress_context(
    records: tuple[StoredRuntimeValue, ...],
    *,
    materialized_locations_by_address: Mapping[
        RuntimeArtifactAddress, tuple[RuntimeArtifactLocation, ...]
    ],
) -> dict | None:
    """Project one RuntimeValueStore observation delta through owned payloads."""

    return ProgressContextPayload.context_of(
        RuntimeArtifactProgressPayload.from_records(records),
        live_measurement_progress_payload_from_records(
            records,
            materialized_locations_by_address=materialized_locations_by_address,
        ),
    )


def _execute_axis_with_sequential_combinations(
    pipeline_definition: List[AbstractStep],
    axis_contexts: TransportAxisContexts,
    lane_context: WorkerLaneExecutionContext,
    runtime_observation_mode: type[RuntimeObservationMode],
    cancellation: ExecutionCancellationSignal | None = None,
    release_axis_resources: bool = True,
) -> ExecutionResult:
    """Execute all sequential combinations for a single axis in order."""

    if not axis_contexts:
        raise ValueError(
            "axis_contexts cannot be empty - this indicates a bug in the caller"
        )

    _, first_context = axis_contexts[0]
    axis_id = first_context.require_axis_id()
    total_steps = len(pipeline_definition)
    completed_axis_steps = _completed_axis_step_count(first_context, total_steps)

    lane_context.emit(
        axis_id=axis_id,
        step_name=PIPELINE_PROGRESS_STEP_NAME,
        phase=AxisStartedProgressPhase,
        status=StartedProgressStatus,
        completed=0,
        total=total_steps,
        percent=0.0,
    )

    runtime_observations: list[RuntimeContextObservation] = []
    for context_key, compiled_context in axis_contexts:
        if cancellation is not None:
            try:
                cancellation.raise_if_requested(f"before context {context_key}")
            except ExecutionCancelledError as exc:
                return ExecutionCancelled(
                    axis_id=axis_id,
                    error_message=str(exc),
                    runtime_observation=RuntimeExecutionObservation(
                        contexts=tuple(runtime_observations),
                    ),
                )
        context = compiled_context.executing(lane_context)
        try:
            with context:
                result = _execute_single_axis_static(
                    pipeline_definition,
                    context,
                    lane_context,
                    context_key=context_key,
                    cancellation=cancellation,
                    runtime_observation_mode=runtime_observation_mode,
                )
                observation = RuntimeContextObservation.from_context(
                    context_key=context_key,
                    context=context,
                    records=tuple(context.runtime_value_store.observed_values),
                    runtime_observation_mode=runtime_observation_mode,
                    outputs=StepExecutionObservation.combine(
                        item.outputs for item in result.runtime_observation.contexts
                    ),
                )
        finally:
            # Required records and table projections now belong to the
            # observation. This execution ends here: release its image cache
            # and records now instead of waiting for the context to be collected.
            context.release_execution_image_cache()
            if release_axis_resources:
                _release_runtime_resources((context,), owner=f"axis {axis_id}")
            context.runtime_value_store.clear()
        if observation.records or not observation.outputs.is_empty:
            runtime_observations.append(observation)

        stopped = result.stopped_for_combination(
            context_key,
            runtime_observations,
        )
        if stopped is not None:
            logger.error(
                f"🔄 WORKER: Combination {context_key} failed for axis {axis_id}"
            )
            lane_context.emit(
                axis_id=axis_id,
                step_name=PIPELINE_PROGRESS_STEP_NAME,
                phase=stopped.progress_phase,
                status=stopped.progress_status,
                completed=0,
                total=total_steps,
                percent=0.0,
                message=stopped.error_message,
            )
            return stopped

    lane_context.emit(
        axis_id=axis_id,
        step_name=PIPELINE_PROGRESS_STEP_NAME,
        phase=AxisCompletedProgressPhase,
        status=SuccessProgressStatus,
        completed=completed_axis_steps,
        total=total_steps,
        percent=(completed_axis_steps / total_steps) * 100.0,
    )
    return ExecutionSucceeded(
        axis_id=axis_id,
        runtime_observation=RuntimeExecutionObservation(
            contexts=tuple(runtime_observations),
        ),
    )


def _release_runtime_resources(
    contexts: Iterable[CompiledContext],
    *,
    owner: str,
) -> None:
    """Attempt every independent teardown stage at its process ownership boundary."""

    context_values = tuple(contexts)
    with ExitStack() as cleanup:
        cleanup.callback(
            lambda: FrameworkDeviceAssignment.merge(
                tuple(
                    step_plan.device_assignment
                    for context in context_values
                    for step_plan in context.step_plans.values()
                )
            ).cleanup_loaded()
        )
        cleanup.callback(reset_memory_backend)
        logger.debug("Releasing runtime frameworks after %s", owner)


def _completed_axis_step_count(
    context: CompiledContext,
    total_steps: int,
) -> int:
    """Return the pipeline position where terminal dataset-scoped processing begins."""

    return min(
        (
            step_index
            for step_index, step_plan in context.step_plans.items()
            if step_plan.execution_scope.spans_dataset
        ),
        default=total_steps,
    )


def _execute_single_axis_static(
    pipeline_definition: List[AbstractStep],
    context: ExecutingContext,
    lane_context: WorkerLaneExecutionContext,
    *,
    context_key: str,
    cancellation: ExecutionCancellationSignal | None = None,
    runtime_observation_mode: type[RuntimeObservationMode] = MergeAllRuntimeRecords,
) -> ExecutionResult:
    """Execute one compiled axis context against the compiled pipeline."""

    axis_id = context.require_axis_id()
    total_steps = len(pipeline_definition)

    if not pipeline_definition:
        error_msg = f"Empty pipeline_definition for axis {axis_id}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    runtime_value_store = context.runtime_value_store
    # Full-value observations, debug replay and viewer histories own their
    # original retention contract. Ordinary execution can retire dead inputs
    # only after the step's output/progress consumers have completed.
    release_consumed = (
        runtime_observation_mode.handle_execute_single_axis_static(lane_context, context)
    )
    checkpoint_refs = (
        frozenset(
            output.ref().for_plan_type(ArtifactInputPlan)
            for plan in context.step_plans.values()
            if plan.requires_main_flow_checkpoint(context.step_plans)
            for output in plan.artifact_outputs.values()
        )
        if release_consumed
        else frozenset()
    )

    try:
        for step_index, step in enumerate(pipeline_definition):
            if cancellation is not None:
                cancellation.raise_if_requested(f"before step {step_index + 1}")
            step_plan = context.step_plans[step_index]
            compiled_pattern = step_plan.compiled_function_pattern
            if (
                compiled_pattern is not None
                and compiled_pattern.execution_scope.spans_dataset
            ):
                continue
            step_name = step_plan.step_name
            if not lane_context.debug_execution_policy.should_execute_step(step_index):
                if lane_context.debug_execution_policy.should_reuse_step_outputs(
                    step_index
                ):
                    observation_cursor = runtime_value_store.observation_cursor()
                    lane_context.debug_execution_policy.prepare_reused_step_outputs(
                        step_index=step_index,
                        step_name=step_name,
                        step_scope_id=step_plan.step_scope_id,
                        context=context,
                        artifact_outputs=step_plan.artifact_outputs,
                    )
                    observed_records = runtime_value_store.observed_values_after(
                        observation_cursor
                    )
                    reused_outputs = preview_reused_step_outputs(
                        step_plan,
                        context,
                        observed_records,
                    )
                    runtime_progress_context = _runtime_observation_progress_context(
                        observed_records,
                        materialized_locations_by_address=reused_outputs.materialized_locations_by_address,
                    )
                    context.record_completed_step_outputs(reused_outputs)
                    lane_context.emit(
                        axis_id=axis_id,
                        step_name=step_name,
                        phase=StepCompletedProgressPhase,
                        status=SuccessProgressStatus,
                        completed=step_index + 1,
                        total=total_steps,
                        percent=((step_index + 1) / total_steps) * 100.0,
                        message="Reused warm debug artifacts",
                        context=runtime_progress_context,
                    )
                continue

            lane_context.emit(
                axis_id=axis_id,
                step_name=step_name,
                phase=StepStartedProgressPhase,
                status=StartedProgressStatus,
                completed=step_index,
                total=total_steps,
                percent=(step_index / total_steps) * 100.0,
            )

            observation_cursor = runtime_value_store.observation_cursor()
            step_observation = step.process(context, step_index)
            context.record_completed_step_outputs(step_observation)
            observed_records = runtime_value_store.observed_values_after(
                observation_cursor
            )
            runtime_progress_context = _runtime_observation_progress_context(
                observed_records,
                materialized_locations_by_address=step_observation.materialized_locations_by_address,
            )

            lane_context.emit(
                axis_id=axis_id,
                step_name=step_name,
                phase=StepCompletedProgressPhase,
                status=SuccessProgressStatus,
                completed=step_index + 1,
                total=total_steps,
                percent=((step_index + 1) / total_steps) * 100.0,
                context=runtime_progress_context,
            )
            if lane_context.debug_execution_policy.step_stop_strategy().should_stop_after_step(
                step_index=step_index,
                step_name=step_name,
            ):
                break
            del observed_records
            if release_consumed:
                step_plan.release_unconsumed_values(
                    runtime_value_store,
                    checkpoint_refs,
                    runtime_observation_mode,
                    context,
                )

    except ExecutionControlRequest as request:
        return ExecutionControlRequested(
            axis_id=axis_id,
            failed_combination=context_key,
            request=request,
            runtime_observation=RuntimeExecutionObservation.from_completed_outputs(
                {context_key: context}
            ),
        )
    except ExecutionCancelledError as exc:
        return ExecutionCancelled(
            axis_id=axis_id,
            error_message=str(exc),
            runtime_observation=RuntimeExecutionObservation.from_completed_outputs(
                {context_key: context}
            ),
        )
    except Exception as exc:
        logger.exception(
            "Axis %s failed while retaining completed output facts", axis_id
        )
        return ExecutionFailed(
            axis_id=axis_id,
            failed_combination=context_key,
            error_message=str(exc),
            runtime_observation=RuntimeExecutionObservation.from_completed_outputs(
                {context_key: context}
            ),
        )

    return ExecutionSucceeded(
        axis_id=axis_id,
        runtime_observation=RuntimeExecutionObservation.from_completed_outputs(
            {context_key: context}
        ),
    )
