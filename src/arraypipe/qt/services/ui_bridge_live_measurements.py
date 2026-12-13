"""Domainless pollable UI bridge state surface for live measurement previews."""

from __future__ import annotations

from typing import ClassVar

from formbridge.bridge.contracts import (
    UiOwnedStateSurfaceDeclaration,
    UiStateSurfaceProviderIdentity,
    state_surface_declaration_for_identity,
)
from formbridge.bridge.dto import (
    UiLiveOverviewItem,
    UiLiveOverviewMetric,
    UiLiveOverviewSection,
)
from formbridge.selection import SelectionScope

from arraypipe.agent.dto.ui_bridge import UiLiveMeasurementsState
from arraypipe.authoring.ui_identities import DatasetLiveMeasurementsStateSurfaceIdentity
from arraypipe.qt.services.ui_bridge_state_surface import (
    SelectionScopedUiStateSurfaceProvider,
)
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.session.live_measurements import UiLiveMeasurementEntryState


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


class LiveMeasurementsStateSurfaceProvider(SelectionScopedUiStateSurfaceProvider):
    """Pollable quantitative results backed by the dataset manager's session."""

    state_label: ClassVar[str] = "Live measurements state"
    state_class: ClassVar[type[UiLiveMeasurementsState]] = UiLiveMeasurementsState
    widget_class: ClassVar[type[ArrayPipeDatasetManagerWidget]] = (
        ArrayPipeDatasetManagerWidget
    )
    identity: ClassVar[UiStateSurfaceProviderIdentity] = (
        live_measurements_state_identity(ArrayPipeDatasetManagerWidget)
    )

    @classmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration:
        return live_measurements_state_declaration(cls.widget_class)

    def _summary_counts(self) -> tuple[int, int]:
        all_entries = self._manager.session.live_measurements.semantic_entries()
        selected_dataset_ids = self._selected_dataset_ids()
        return (
            sum(entry.subject_id in selected_dataset_ids for entry in all_entries),
            len(all_entries),
        )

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
        return self._build_state(
            selection_mode=scope.name,
            selected_scope_ids=self._manager.selection_scope_ids(),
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

    def _revision_parts(
        self,
        state: UiLiveMeasurementsState,
        selection_mode: str,
    ) -> tuple[object, ...]:
        del selection_mode
        return (
            state.selection_mode,
            state.selected_scope_ids,
            state.retained_entry_count,
            state.entries,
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
