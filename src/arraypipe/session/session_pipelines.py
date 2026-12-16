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
from arraypipe.array_steps.function_step import FunctionStep
from formbridge.services.scope_token_service import ScopeTokenService
from objectstate.object_state import ObjectStateRegistry
from formbridge.services.zmq_server_info import BaseServerInfo
from formbridge.services.interval_snapshot_poller import CallbackIntervalSnapshotPollerPolicy
from arraypipe.session.progress_notifications import DebugSnapshotAvailableNotification
from zmqruntime.progress import EventRegistryMutation
from formbridge.services.zmq_server_info import ExecutionServerInfo
from formbridge.services.interval_snapshot_poller import IntervalSnapshotPoller
from arraypipe.execution.session_events import LiveMeasurementAvailable
from arraypipe.session.progress_notifications import LiveMeasurementAvailableNotification
from arraypipe.progress.live_measurements import LiveMeasurementPayloadError
from arraypipe.progress.types import ProgressEvent
from arraypipe.execution.session_events import RuntimeArtifactAvailable
from arraypipe.session.progress_notifications import RuntimeArtifactAvailableNotification
from arraypipe.progress.runtime_artifacts import RuntimeArtifactPayloadError
from arraypipe.progress.debug_projection import RuntimeProjectionBuilder
from arraypipe.progress.debug_projection import RuntimeProjectionBundle
from arraypipe.progress.debug_projection import RuntimeProjectionSource
from arraypipe.session.session_state import SessionState
from arraypipe.progress.types import as_execution_server_info
from arraypipe.session.progress import execution_server_status_text
from arraypipe.session.progress import logger
import threading
from arraypipe.execution.session_events import AvailabilityChanged
from arraypipe.session.datasets import DatasetRow
from arraypipe.dataset_sources.dataset_scopes import DatasetScope
from arraypipe.dataset_sources.dataset_scopes import DatasetScopeKind
from arraypipe.dataset_sources.dataset_scopes import DatasetScopeOffer
from arraypipe.execution.session_events import DatasetStateChanged
from objectstate.object_state import ObjectState
from arraypipe.execution.orchestrator_states import OrchestratorCreated
from pathlib import Path
from arraypipe.dataset_sources.dataset_scopes import PreparedWorkspaceScope
from arraypipe.execution.session_events import SelectionChanged
from arraypipe.dataset_sources.source import SourceSelectionRole
from polystore.base import _create_storage_registry
from arraypipe.session.datasets import write_dataset_scope_ids


class SessionPipelines(SessionState):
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

    def _start_progress(self, *, interval_seconds: float) -> None:
        self._progress_interval_seconds = interval_seconds
        self._projection_builder = RuntimeProjectionBuilder()
        self._progress_dirty = threading.Event()
        self._progress_closed = threading.Event()
        self._registry_subscription = self.progress_tracker.subscribe_mutations(
            self._on_registry_mutation
        )
        self._server_info_poller = IntervalSnapshotPoller[ExecutionServerInfo](
            CallbackIntervalSnapshotPollerPolicy(
                fetch_snapshot_fn=self._fetch_server_info_snapshot,
                clone_snapshot_fn=lambda snapshot: snapshot,
                poll_interval_seconds_value=1.0,
                on_snapshot_changed_fn=lambda _snapshot: self.mark_progress_dirty(),
                on_poll_error_fn=lambda error: logger.debug(
                    "Server info poll failed: %s", error
                ),
            )
        )
        self._progress_thread = threading.Thread(
            target=self._run_progress, name="arraypipe-session-progress", daemon=True
        )
        self._progress_thread.start()

    def set_progress_interval(self, interval_seconds: float) -> None:
        self._progress_interval_seconds = interval_seconds

    def close_progress(self) -> None:
        self._progress_closed.set()
        self._progress_dirty.set()
        self._registry_subscription.release()

    def _run_progress(self) -> None:
        while not self._progress_closed.is_set():
            self._progress_closed.wait(self._progress_interval_seconds)
            if self._progress_closed.is_set():
                return
            client_connected = self.client.has_client()
            if not (self._progress_dirty.is_set() or client_connected):
                continue
            try:
                self.main_thread.post(self._progress_tick)
            except (RuntimeError, ValueError) as error:  # dispatcher closed during shutdown
                logger.debug("Progress tick not dispatched: %s", error)
                return

    def _progress_tick(self) -> None:
        if self.client.has_client():
            self._server_info_poller.tick()
        if self._progress_dirty.is_set():
            self.rebuild_runtime_projection()

    def reset_progress_for_new_batch(self) -> None:
        tracker = self.progress_tracker
        for execution_id in list(tracker.get_execution_ids()):
            tracker.clear_execution(execution_id)
        self.install_runtime_projection(RuntimeProjectionBundle.empty())
        self._server_info_poller.reset()
        self.mark_progress_dirty()

    def clear_execution_progress(self, execution_id: str) -> None:
        """Remove one execution's progress and rebuild the projection."""

        self.progress_tracker.clear_execution(execution_id)
        self.rebuild_runtime_projection()

    def rebuild_runtime_projection(self) -> None:
        """Rebuild the runtime projection from tracked events and publish it."""

        self._progress_dirty.clear()
        tracker = self.progress_tracker
        events_by_execution = {
            execution_id: tracker.get_events(execution_id)
            for execution_id in tracker.get_execution_ids()
        }
        server_info = self._server_info_poller.get_snapshot_copy()
        debug_context = self.current_debug_context()
        bundle = self._projection_builder.build(
            RuntimeProjectionSource(
                events_by_execution=events_by_execution,
                running_executions=(
                    () if server_info is None else server_info.running_execution_entries
                ),
                queued_executions=(
                    () if server_info is None else server_info.queued_execution_entries
                ),
                session=None if debug_context is None else debug_context.active_session,
                terminal_summary=(
                    None if debug_context is None else debug_context.terminal_summary
                ),
                snapshots=() if debug_context is None else debug_context.snapshots,
            )
        )
        self.install_runtime_projection(bundle)
        self.publish(
            StatusReported(execution_server_status_text(bundle.execution))
        )

    def on_progress(self, message: dict) -> None:
        session = self
        try:
            event = ProgressEvent.from_dict(message)
            if not session.progress_tracker.register_event(event.execution_id, event):
                return
            debug_notification = DebugSnapshotAvailableNotification.from_progress_event(
                event,
                zmq_client=session.client.zmq_client,
            )
            if debug_notification is not None:
                session.main_thread.post(
                    lambda: session.record_debug_snapshot(debug_notification)
                )
            try:
                live = LiveMeasurementAvailableNotification.from_progress_event(event)
            except LiveMeasurementPayloadError as error:
                logger.warning(
                    "Malformed live measurement progress context for "
                    "execution_id=%s axis_id=%s step_name=%s: %s",
                    event.execution_id,
                    event.axis_id,
                    event.step_name,
                    error,
                )
            else:
                if live is not None:
                    session.live_measurements.add_notification(live)
                    session.publish(LiveMeasurementAvailable(live))
            try:
                artifact = RuntimeArtifactAvailableNotification.from_progress_event(event)
            except RuntimeArtifactPayloadError as error:
                logger.warning(
                    "Malformed runtime artifact progress context for "
                    "execution_id=%s axis_id=%s step_name=%s: %s",
                    event.execution_id,
                    event.axis_id,
                    event.step_name,
                    error,
                )
            else:
                if artifact is not None:
                    session.publish(RuntimeArtifactAvailable(artifact))
        except Exception as error:
            logger.warning("Failed to parse/register progress event: %s", error)

    def _on_registry_mutation(
        self,
        _mutation: EventRegistryMutation[ProgressEvent],
    ) -> None:
        self.mark_progress_dirty()

    def mark_progress_dirty(self) -> None:
        self._progress_dirty.set()

    def _fetch_server_info_snapshot(self) -> ExecutionServerInfo:
        pong = self.client.require_client().get_server_info_snapshot()
        parsed = BaseServerInfo.from_response(pong)
        execution_info = as_execution_server_info(parsed)
        if execution_info is None:
            raise ValueError(
                f"Expected ExecutionServerInfo, got {type(parsed).__name__}"
            )
        return execution_info

    def dataset_scope_ids(self) -> list[str]:
        return dataset_scope_ids()

    def dataset_rows(self) -> list[DatasetRow]:
        return [DatasetRow.of(scope_id) for scope_id in dataset_scope_ids()]

    def dataset_name(self, scope_id: str) -> str:
        return DatasetScope.parse(scope_id).display_name

    def orchestrator(self, scope_id: str) -> PipelineOrchestrator:
        orchestrator = PipelineOrchestrator.registered_at(scope_id)
        if orchestrator is None:
            raise RuntimeError(f"Dataset {scope_id!r} has no orchestrator.")
        return orchestrator

    def is_initialized(self, scope_id: str) -> bool:
        orchestrator = PipelineOrchestrator.registered_at(scope_id)
        return (
            orchestrator is not None
            and orchestrator.state.has_completed_initialization
        )

    def require_definition_mutation_allowed_for_object_scope(self, scope_id: str) -> None:
        """Authorize an ObjectState mutation that may belong to a dataset."""

        if not scope_id:
            self.require_definition_mutation_allowed()
            return
        for row in self.dataset_rows():
            if row.scope.owns_object_state_scope(scope_id):
                self.require_definition_mutation_allowed(row.scope.scope_id)
                return

    def add_dataset_roots(
        self,
        roots: Iterable[Path | str],
        execution_root: Path | str | None = None,
    ) -> tuple[str, ...]:
        """Add one row per scope each root offers; return the added scope ids.

        With ``execution_root``, the single root becomes one row that executes
        on that separately prepared root.
        """

        roots = tuple(self.dataset_access.require_readable(Path(root)) for root in roots)
        offers: tuple[DatasetScopeOffer, ...]
        if execution_root is not None:
            if len(roots) != 1:
                raise ValueError("A prepared execution root needs exactly one root.")
            offers = (
                DatasetScopeOffer(
                    PreparedWorkspaceScope.scope_for(
                        roots[0],
                        self.dataset_access.require_readable(Path(execution_root)),
                    ),
                    select_by_default=True,
                ),
            )
        else:
            offers = tuple(
                offer for root in roots for offer in DatasetScopeKind.offers_for_root(root)
            )
        added = self._add_scopes(
            tuple(offer.scope for offer in offers),
            label="add datasets",
        )
        if not added:
            self.publish(StatusReported("No new datasets added (duplicates skipped)"))
            return ()
        preferred = next(
            (
                offer.scope.scope_id
                for offer in offers
                if offer.select_by_default and offer.scope.scope_id in added
            ),
            added[-1],
        )
        self.select((preferred,))
        self.publish(
            StatusReported(
                f"Added {len(added)} dataset(s): "
                + ", ".join(self.dataset_name(scope_id) for scope_id in added)
            )
        )
        return added

    def ensure_datasets(self, scope_ids: Iterable[str]) -> tuple[str, ...]:
        """Register every scope id not yet in the list; return those added."""

        added = self._add_scopes(
            tuple(DatasetScope.parse(str(scope_id)) for scope_id in scope_ids),
            label="register orchestrators",
        )
        if added:
            self.publish(StatusReported(f"Added {len(added)} dataset(s) from code"))
        return added

    def _add_scopes(
        self,
        scopes: tuple[DatasetScope, ...],
        *,
        label: str,
        source_role: type[SourceSelectionRole] | None = None,
    ) -> tuple[str, ...]:
        current = dataset_scope_ids()
        added: list[str] = []
        for scope in scopes:
            if scope.scope_id in current or scope.scope_id in added:
                continue
            self._create_orchestrator(scope, source_role=source_role)
            added.append(scope.scope_id)
        if added:
            with ObjectStateRegistry.atomic(label):
                write_dataset_scope_ids([*current, *added])
            self.refresh()
        return tuple(added)

    def _create_orchestrator(
        self,
        scope: DatasetScope,
        *,
        source_role: type[SourceSelectionRole] | None = None,
    ) -> ObjectState:
        existing = ObjectStateRegistry.get_by_scope(scope.scope_id)
        if existing is not None:
            return existing
        orchestrator = PipelineOrchestrator(
            dataset_root=scope.root,
            storage_registry=_create_storage_registry(),
            selected_pipeline_path=scope.pipeline_path,
            transport_config=self.client.config,
        )
        if source_role is not None:
            orchestrator.apply_pipeline_config(
                source_role.pipeline_config_for_source(orchestrator.pipeline_config)
            )
        state = ObjectState(
            object_instance=orchestrator,
            scope_id=scope.scope_id,
            parent_state=ObjectStateRegistry.get_by_scope(""),
        )
        ObjectStateRegistry.register(state)
        self.publish(DatasetStateChanged(scope.scope_id, OrchestratorCreated))
        return state

    def _split_dataset_scopes(self) -> None:
        """Expand persisted plain roots that a registered kind now splits into rows."""

        scope_ids = tuple(dataset_scope_ids())
        expanded: list[str] = []
        created: list[DatasetScope] = []
        for scope_id in scope_ids:
            scope = DatasetScope.parse(scope_id)
            offers = (
                DatasetScopeKind.offers_for_root(scope.root)
                if scope.scope_id == str(scope.root)
                else ()
            )
            targets = tuple(offer.scope for offer in offers) or (scope,)
            if any(target.scope_id != scope_id for target in targets):
                created.extend(targets)
            for target in targets:
                if target.scope_id not in expanded:
                    expanded.append(target.scope_id)
        if tuple(expanded) == scope_ids:
            return
        with ObjectStateRegistry.atomic("split dataset scopes"):
            for scope in created:
                self._create_orchestrator(scope)
            write_dataset_scope_ids(expanded)
        logger.info("Split dataset scopes: %s -> %s", list(scope_ids), expanded)

    def delete_datasets(self, scope_ids: Iterable[str]) -> None:
        doomed = {str(scope_id) for scope_id in scope_ids}
        active = sorted(scope_id for scope_id in doomed if self.has_active_work(scope_id))
        if active:
            raise RuntimeError(
                "Cannot delete a dataset with active initialization, compilation, "
                f"or execution: {', '.join(active)}. Other datasets remain available."
            )
        names = ", ".join(self.dataset_name(scope_id) for scope_id in sorted(doomed))
        with ObjectStateRegistry.atomic(f"delete datasets {names}"):
            remaining = [
                scope_id for scope_id in dataset_scope_ids() if scope_id not in doomed
            ]
            write_dataset_scope_ids(remaining)
            for scope_id in doomed:
                ObjectStateRegistry.unregister_scope_and_descendants(scope_id)
                self.compiled.pop(scope_id, None)
        selection = tuple(s for s in self.selected_scope_ids if s not in doomed)
        if not selection and remaining:
            selection = (remaining[0],)
        self.select(selection)
        self.refresh()

    def sync_datasets(self, scope_ids: tuple[str, ...]) -> None:
        """Make the dataset list exactly ``scope_ids``."""

        requested = tuple(dict.fromkeys(str(scope_id) for scope_id in scope_ids))
        removed = [s for s in dataset_scope_ids() if s not in set(requested)]
        if removed:
            self.delete_datasets(removed)
        self.ensure_datasets(requested)
        if self.current_scope_id not in requested:
            self.select(requested[:1])

    def reorder_dataset(self, from_index: int, to_index: int) -> None:
        scope_ids = dataset_scope_ids()
        scope_ids.insert(to_index, scope_ids.pop(from_index))
        write_dataset_scope_ids(scope_ids)
        self.publish(DatasetsChanged())

    def select(self, scope_ids: Iterable[str]) -> None:
        selection = tuple(scope_ids)
        current = selection[0] if selection else ""
        if selection == self.selected_scope_ids and current == self.current_scope_id:
            return
        self.selected_scope_ids = selection
        self.current_scope_id = current
        self.publish(SelectionChanged(selection, current))
        self.publish(AvailabilityChanged())
