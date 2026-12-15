"""Pipeline editing, step mutations, compilation invalidation, and workspace import."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from arraypipe.execution.input_workspace import InputWorkspacePreparationResult
from arraypipe.execution.orchestrator_states import OrchestratorReady
from arraypipe.execution.session_events import (
    DatasetsChanged,
    PipelineChanged,
    PipelineImported,
    StatusReported,
)
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.session.datasets import dataset_scope_ids
from arraypipe.session.pipelines import PipelineObjectStateBinding
from arraypipe.session.progress import ExecutionProgress
from arraypipe.session.session_datasets import SessionDatasets
from arraypipe.array_steps.function_step import FunctionStep
from formbridge.services.scope_token_service import ScopeTokenService
from objectstate.object_state import ObjectStateRegistry


class SessionPipelines(SessionDatasets, ExecutionProgress):
    """Owns pipeline step mutations, compilation invalidation, and workspace import."""

    def clear_execution_tracking(self, scope_id: str) -> None:
        execution_id = self.batch[scope_id].remove()
        if execution_id:
            self.clear_execution_progress(execution_id)

    def retire_execution_tracking(self, scope_id: str) -> None:
        execution_id = self.batch[scope_id].retire_execution()
        if execution_id:
            self.clear_execution_progress(execution_id)

    def pipeline_steps(self, scope_id: str) -> list[FunctionStep]:
        return PipelineObjectStateBinding.for_dataset(scope_id).steps()

    @staticmethod
    def step_scope_id(scope_id: str, step: FunctionStep) -> str:
        return ScopeTokenService.build_scope_id(scope_id, step)

    @contextmanager
    def _atomic_pipeline_step_mutation(
        self,
        scope_id: str,
        label: str,
    ) -> Iterator[list[FunctionStep]]:
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        with ObjectStateRegistry.atomic(label):
            yield steps
        self.pipeline_changed(scope_id)

    def add_step(
        self,
        scope_id: str,
        staged_step: FunctionStep,
        edited_step: FunctionStep,
        staged_scope_id: str,
    ) -> None:
        """Append a step staged for editing, under the staged step's scope."""

        label = f"add step {edited_step.name}"
        with self._atomic_pipeline_step_mutation(scope_id, label) as steps:
            ScopeTokenService.transfer_token(scope_id, staged_step, edited_step)
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps([*steps, edited_step])
            ObjectStateRegistry.record_snapshot(label, staged_scope_id)
        self.publish(StatusReported(f"Added new step: {edited_step.name}"))

    def replace_step(
        self,
        scope_id: str,
        current_step: FunctionStep,
        edited_step: FunctionStep,
    ) -> None:
        self.require_definition_mutation_allowed(scope_id)
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).replace_step(
            current_step, edited_step
        )
        self.pipeline_changed(scope_id)
        self.publish(StatusReported(f"Updated step: {edited_step.name}"))

    def move_step(self, scope_id: str, from_index: int, to_index: int) -> None:
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        steps.insert(to_index, steps.pop(from_index))
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).update_steps(
            steps
        )
        ObjectStateRegistry.record_snapshot("reorder steps", scope_id=scope_id)
        self.pipeline_changed(scope_id)

    def insert_steps(
        self,
        scope_id: str,
        index: int,
        new_steps: list[FunctionStep],
    ) -> None:
        names = ", ".join(step.name for step in new_steps)
        with self._atomic_pipeline_step_mutation(
            scope_id, f"paste {len(new_steps)} step(s): {names}"
        ) as steps:
            for step in new_steps:
                ScopeTokenService.ensure_token(scope_id, step)
            steps[index:index] = new_steps
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(steps)

    def delete_steps(self, scope_id: str, step_scope_ids: Iterable[str]) -> None:
        doomed = set(step_scope_ids)
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        kept = [step for step in steps if self.step_scope_id(scope_id, step) not in doomed]
        names = [step.name for step in steps if step not in kept]
        with self._atomic_pipeline_step_mutation(
            scope_id, f"delete steps {', '.join(names)}"
        ):
            for step_scope_id in doomed:
                ObjectStateRegistry.unregister_scope_and_descendants(step_scope_id)
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(kept)

    def set_pipeline(self, scope_id: str, steps: list[FunctionStep]) -> None:
        """Replace one dataset's pipeline steps."""

        self.require_definition_mutation_allowed(scope_id)
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).update_steps(
            list(steps)
        )
        self.pipeline_changed(scope_id)

    def pipeline_changed(self, scope_id: str) -> None:
        """A dataset's steps changed: its compilation no longer applies."""

        self.require_definition_mutation_allowed(scope_id)
        self.invalidate_compilation(scope_id)
        for sessions in (self.debug_sessions, self.inspected_debug_sessions):
            debug_session = sessions.get(scope_id)
            if debug_session is not None:
                sessions[scope_id] = debug_session.mark_dirty_from_cursor()
                sessions[scope_id].for_sessions_scope_id_pipeline_changed(self)
        self.publish(PipelineChanged(scope_id))
        self.publish(DatasetsChanged())

    def invalidate_compilation(self, scope_id: str) -> None:
        if scope_id in self.compiled:
            self.clear_compiled(scope_id)
        if self.batch[scope_id].is_active:
            return
        self.clear_execution_tracking(scope_id)
        orchestrator = ObjectStateRegistry.get_object(scope_id)
        if (
            orchestrator is not None
            and orchestrator.state.resets_to_ready_on_invalidation
        ):
            self.set_dataset_state(scope_id, OrchestratorReady)

    def import_workspace_pipeline(
        self,
        scope_id: str,
        workspace: InputWorkspacePreparationResult,
    ) -> None:
        """Adopt the pipeline and config a prepared input workspace carries."""

        workspace.apply_to_session(self, scope_id)
        steps = workspace.pipeline_steps
        if steps is not None:
            if not steps:
                raise RuntimeError(f"Pipeline import produced no steps for {scope_id}.")
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(list(steps))
            self.publish(
                StatusReported(
                    f"Imported {len(steps)} step(s) for {self.dataset_name(scope_id)}"
                )
            )
        self.publish(PipelineImported(scope_id))

    def import_initialized_pipelines(self) -> None:
        for scope_id in dataset_scope_ids():
            orchestrator = PipelineOrchestrator.registered_at(scope_id)
            if orchestrator is not None:
                workspace = orchestrator.input_workspace_preparation_result
                if workspace is not None:
                    self.import_workspace_pipeline(scope_id, workspace)
