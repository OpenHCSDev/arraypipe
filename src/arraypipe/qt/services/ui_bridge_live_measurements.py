"""Domainless pollable UI bridge state surface for live measurement previews."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import ClassVar

from formbridge.bridge.contracts import (
    UiBridgeSnapshotProviderABC,
    UiOwnedStateSurfaceDeclaration,
    UiStateSurfaceProviderABC,
    UiStateSurfaceProviderIdentity,
    state_surface_declaration_for_identity,
)
from formbridge.bridge.dto import (
    UiLiveOverviewItem,
    UiLiveOverviewMetric,
    UiLiveOverviewSection,
    UiStateSurfaceDocument,
    UiStateSurfaceRequest,
    UiStateSurfaceSummary,
)
from formbridge.contracts import AgentError
from formbridge.selection import AllItems, SelectedItems, SelectionScope
from objectstate.object_state import ObjectStateRegistry
from python_introspect import to_jsonable

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.ui_bridge import UiLiveMeasurementsState
from arraypipe.authoring.ui_identities import DatasetLiveMeasurementsStateSurfaceIdentity
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.session.live_measurements import UiLiveMeasurementEntryState

LIVE_MEASUREMENT_PROJECTION_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)


def live_measurements_state_declaration(
    widget_class: type[ArrayPipeDatasetManagerWidget],
) -> UiOwnedStateSurfaceDeclaration:
    return state_surface_declaration_for_identity(
        widget_class.UI_STATE_SURFACE_DECLARATIONS,
        DatasetLiveMeasurementsStateSurfaceIdentity,
    )


def live_measurements_state_identity(
    widget_class: type[ArrayPipeDatasetManagerWidget],
) -> UiStateSurfaceProviderIdentity:
    return UiStateSurfaceProviderIdentity.from_owner(
        live_measurements_state_declaration(widget_class),
        widget_declaration=widget_class.UI_BRIDGE_WIDGET_IDENTITY,
    )


class LiveMeasurementsStateSurfaceProvider(UiStateSurfaceProviderABC):
    """Pollable quantitative results backed by the dataset manager's session."""

    widget_class: ClassVar[type[ArrayPipeDatasetManagerWidget]] = (
        ArrayPipeDatasetManagerWidget
    )
    identity: ClassVar[UiStateSurfaceProviderIdentity] = (
        live_measurements_state_identity(ArrayPipeDatasetManagerWidget)
    )

    def __init__(
        self,
        manager: ArrayPipeDatasetManagerWidget,
        *,
        snapshot_provider: UiBridgeSnapshotProviderABC,
    ) -> None:
        self._manager = manager
        self._snapshot_provider = snapshot_provider

    @classmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration:
        return live_measurements_state_declaration(cls.widget_class)

    def summary(self) -> UiStateSurfaceSummary:
        all_entries = self._manager.session.live_measurements.semantic_entries()
        selected_dataset_ids = self._selected_dataset_ids()
        return UiStateSurfaceSummary(
            schema_version=SCHEMA_VERSION,
            identity=self.identity.as_surface_identity(),
            title=self.identity.title,
            widget_id=self.identity.widget_id,
            readable=True,
            supported_selection_modes=(
                SelectedItems.name,
                AllItems.name,
            ),
            current_selection_count=sum(
                entry.subject_id in selected_dataset_ids for entry in all_entries
            ),
            total_scope_count=len(all_entries),
        )

    def read(self, request: UiStateSurfaceRequest) -> UiStateSurfaceDocument:
        selection_mode = request.resolved_selection_mode(AllItems)
        try:
            state = self._project_state(selection_mode)
        except LIVE_MEASUREMENT_PROJECTION_ERRORS as exc:
            return self._state_error(
                request,
                (AgentError.from_exception("ui_state_surface_read_failed", exc),),
            )

        revision_token = self._revision_token(state)
        state = replace(
            state,
            current_revision_token=revision_token,
            current_snapshot=self._snapshot_provider.current_snapshot(),
            unchanged=request.base_revision_token == revision_token,
        )
        return self._document_from_state(state)

    def overview_sections(self) -> tuple[UiLiveOverviewSection, ...]:
        entries = self._manager.session.live_measurements.semantic_entries()
        return (
            UiLiveOverviewSection(
                section_id=self.identity.surface_id,
                title=self.identity.title,
                summary=(
                    f"{len(entries)} retained table preview(s)"
                    if entries
                    else "No live measurement results yet"
                ),
                metrics=(
                    UiLiveOverviewMetric(
                        key="tables",
                        label="tables",
                        value=str(len(entries)),
                    ),
                    UiLiveOverviewMetric(
                        key="rows",
                        label="rows",
                        value=str(sum(entry.preview.row_count for entry in entries)),
                    ),
                    UiLiveOverviewMetric(
                        key="executions",
                        label="executions",
                        value=str(len({entry.execution_id for entry in entries})),
                    ),
                ),
                items=tuple(
                    self._overview_item(entry)
                    for entry in sorted(
                        entries,
                        key=lambda candidate: candidate.sequence_id,
                        reverse=True,
                    )[:5]
                ),
            ),
        )

    def _project_state(self, selection_mode: str) -> UiLiveMeasurementsState:
        all_entries = self._manager.session.live_measurements.semantic_entries()
        selected_dataset_ids = self._selected_dataset_ids()
        scope = SelectionScope.named(selection_mode)
        entries = tuple(
            entry
            for entry in all_entries
            if scope.keeps(entry.subject_id in selected_dataset_ids)
        )
        entry_states = tuple(self._entry_state(entry) for entry in entries)
        return UiLiveMeasurementsState(
            schema_version=SCHEMA_VERSION,
            summary=self.summary(),
            selection_mode=scope.name,
            selected_scope_ids=self._manager.selection_scope_ids(),
            object_state_token=ObjectStateRegistry.get_token(),
            retained_entry_count=len(all_entries),
            visible_entry_count=len(entry_states),
            total_row_count=sum(entry.preview.row_count for entry in entries),
            latest_sequence_id=max(
                (entry.sequence_id for entry in entries),
                default=None,
            ),
            entries=entry_states,
        )

    @staticmethod
    def _entry_state(entry) -> UiLiveMeasurementEntryState:
        return UiLiveMeasurementEntryState(
            sequence_id=entry.sequence_id,
            execution_id=entry.execution_id,
            subject_id=entry.subject_id,
            axis_id=entry.axis_id,
            step_name=entry.step_name,
            preview=entry.preview,
            truncated_preview_group=entry.truncated_preview_group,
        )

    def _selected_dataset_ids(self) -> frozenset[str]:
        return frozenset(self._manager.selection_scope_ids())

    def _revision_token(self, state: UiLiveMeasurementsState) -> str:
        parts = (
            self.identity.revision_key,
            str(state.object_state_token),
            self._snapshot_provider.current_branch_head_snapshot_id(),
            str(ObjectStateRegistry.get_current_snapshot_index()),
            state.selection_mode,
            state.selected_scope_ids,
            state.retained_entry_count,
            state.entries,
        )
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()

    def _state_error(
        self,
        request: UiStateSurfaceRequest,
        errors: tuple[AgentError, ...],
    ) -> UiStateSurfaceDocument:
        selection_mode = request.resolved_selection_mode(AllItems)
        state = UiLiveMeasurementsState(
            schema_version=SCHEMA_VERSION,
            summary=self.summary(),
            selection_mode=selection_mode,
            selected_scope_ids=(),
            object_state_token=ObjectStateRegistry.get_token(),
            retained_entry_count=0,
            visible_entry_count=0,
            total_row_count=0,
            latest_sequence_id=None,
            entries=(),
            current_revision_token=self._snapshot_provider.revision_token(
                self.identity.revision_key
            ),
            current_snapshot=self._snapshot_provider.current_snapshot(),
            errors=errors,
        )
        return self._document_from_state(state)

    @classmethod
    def _document_from_state(
        cls,
        state: UiLiveMeasurementsState,
    ) -> UiStateSurfaceDocument:
        payload = to_jsonable(state)
        if not isinstance(payload, dict):
            raise TypeError(
                "Live measurements state payload did not serialize to an object."
            )
        return UiStateSurfaceDocument(
            schema_version=state.schema_version,
            summary=state.summary,
            payload_schema=cls._state_declaration().payload_schema,
            payload=payload,
            current_revision_token=state.current_revision_token,
            current_snapshot=state.current_snapshot,
            selection_mode=state.selection_mode,
            selected_scope_ids=state.selected_scope_ids,
            unchanged=state.unchanged,
            warnings=state.warnings,
            errors=state.errors,
        )

    @classmethod
    def _overview_item(cls, entry) -> UiLiveOverviewItem:
        preview = entry.preview
        subject = preview.object_name or preview.source_image_name or "measurements"
        return UiLiveOverviewItem(
            label=f"{entry.step_name}: {preview.address.key.name}",
            status=f"{preview.row_count} row(s)",
            detail=(
                f"{subject}; execution={entry.execution_id}; axis={entry.axis_id}; "
                f"columns={len(preview.columns)}"
            ),
            source_surface_id=cls.identity.surface_id,
            source_widget_id=cls.identity.widget_id,
        )
