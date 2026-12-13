"""Dataset list, selection, orchestrator registration, and dataset config binding."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from arraypipe.dataset_sources.dataset_scopes import (
    DatasetScope,
    DatasetScopeKind,
    DatasetScopeOffer,
    PreparedWorkspaceScope,
)
from arraypipe.dataset_sources.source import SourceSelectionRole
from arraypipe.execution.orchestrator_states import OrchestratorCreated
from arraypipe.execution.session_events import (
    AvailabilityChanged,
    DatasetStateChanged,
    DatasetsChanged,
    SelectionChanged,
    StatusReported,
)
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.session.datasets import (
    DatasetRow,
    dataset_scope_ids,
    write_dataset_scope_ids,
)
from arraypipe.session.session_state import SessionState
from objectstate.object_state import ObjectState, ObjectStateRegistry
from polystore.base import _create_storage_registry


logger = logging.getLogger(__name__)


class SessionDatasets(SessionState):
    """Owns dataset scopes, selection, and orchestrator registration."""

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
