"""Domainless DatasetManager provider set for the PyQt UI bridge."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from formbridge.bridge.contracts import (
    UiActionProviderIdentity,
    UiOwnedStateSurfaceDeclaration,
    UiStateSurfaceProviderIdentity,
    state_surface_declaration_for_identity,
    state_surface_ids_for_action,
)
from formbridge.bridge.dto import (
    UiLiveOverviewItem,
    UiLiveOverviewMetric,
    UiLiveOverviewSection,
    UiLiveOverviewSeverity,
)
from formbridge.bridge.registry import (
    UiBridgeProviderSetABC,
    UiBridgeRegistrationContext,
)
from formbridge.selection import AllItems, SelectionScope
from pyqt_reactive.services.scope_color_service import ScopeColorService

from arraypipe.agent.dto.session import DatasetRowState
from arraypipe.agent.dto.ui_bridge import UiDatasetListState
from arraypipe.authoring.session.views import DatasetListView
from arraypipe.authoring.ui_identities import (
    DatasetListStateSurfaceIdentity,
    DatasetListWidgetIdentity,
)
from arraypipe.execution.execution_state import ExecutionFailed
from arraypipe.qt.services.ui_agent_bridge import (
    UiCodeDocumentExecutionService,
    UiCodeDocumentSourcePolicy,
)
from arraypipe.qt.services.ui_bridge_dataset_orchestrator_document import (
    DatasetManagerOrchestratorCodeDocumentProvider,
)
from arraypipe.qt.services.ui_bridge_live_measurements import (
    LiveMeasurementsStateSurfaceProvider,
)
from arraypipe.qt.services.ui_bridge_session_actions import (
    SessionOperationActionProvider,
)
from arraypipe.qt.services.ui_bridge_state_surface import (
    SelectionScopedUiStateSurfaceProvider,
)
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget


def dataset_manager_state_declaration(
    widget_class: type[ArrayPipeDatasetManagerWidget],
) -> UiOwnedStateSurfaceDeclaration:
    return state_surface_declaration_for_identity(
        widget_class.UI_STATE_SURFACE_DECLARATIONS,
        DatasetListStateSurfaceIdentity,
    )


def dataset_manager_state_identity(
    widget_class: type[ArrayPipeDatasetManagerWidget],
) -> UiStateSurfaceProviderIdentity:
    return UiStateSurfaceProviderIdentity.from_owner(
        dataset_manager_state_declaration(widget_class),
        widget_declaration=widget_class.UI_BRIDGE_WIDGET_IDENTITY,
    )


def dataset_manager_action_provider_identity(
    title: str,
) -> UiActionProviderIdentity:
    return UiActionProviderIdentity.from_widget_declaration(
        DatasetListWidgetIdentity,
        title=title,
    )


class DatasetManagerStateSurfaceProvider(SelectionScopedUiStateSurfaceProvider):
    """Pollable DatasetManager state provider backed by the shared UI projection."""

    state_label: ClassVar[str] = "DatasetManager state"
    state_class: ClassVar[type[UiDatasetListState]] = UiDatasetListState
    widget_class: ClassVar[type[ArrayPipeDatasetManagerWidget]] = (
        ArrayPipeDatasetManagerWidget
    )
    overview_count_key: ClassVar[str] = "datasets"
    overview_count_label: ClassVar[str] = "datasets"
    identity: ClassVar[UiStateSurfaceProviderIdentity] = (
        dataset_manager_state_identity(ArrayPipeDatasetManagerWidget)
    )

    @classmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration:
        return dataset_manager_state_declaration(cls.widget_class)

    def _summary_counts(self) -> tuple[int, int]:
        return (
            len(self._manager.get_selected_items()),
            len(self._manager.datasets),
        )

    def _project_state(self, selection_mode: str) -> UiDatasetListState:
        """The session's dataset list view, with the GUI's scope accents."""
        view = DatasetListView.state_of(self._manager.session)
        rows = tuple(
            replace(
                row,
                scope_accent_color=ScopeColorService.instance()
                .get_accent_color(row.scope_id)
                .name()
                .lower(),
            )
            for row in view.rows
            if SelectionScope.named(selection_mode).keeps(row.selected)
        )
        return self._build_state(
            selection_mode=selection_mode,
            rows=rows,
            selected_scope_ids=view.selected_scope_ids,
            manager_execution_state=view.execution_state,
        )

    def overview_sections(self) -> tuple[UiLiveOverviewSection, ...]:
        state = self._project_state(AllItems.name)
        rows = state.rows
        return (
            UiLiveOverviewSection(
                section_id=self.identity.surface_id,
                title=self.identity.title,
                summary=state.manager_execution_state,
                metrics=(
                    UiLiveOverviewMetric(
                        key=self.overview_count_key,
                        label=self.overview_count_label,
                        value=str(len(rows)),
                    ),
                    UiLiveOverviewMetric(
                        key="selected",
                        label="selected",
                        value=str(sum(1 for row in rows if row.selected)),
                    ),
                    UiLiveOverviewMetric(
                        key="active",
                        label="active",
                        value=str(sum(1 for row in rows if row.execution_active)),
                    ),
                    UiLiveOverviewMetric(
                        key="queued",
                        label="queued",
                        value=str(
                            sum(row.for_row_overview_sections() for row in rows)
                        ),
                    ),
                ),
                items=tuple(self._overview_row_item(row) for row in rows),
            ),
        )

    @classmethod
    def _overview_row_item(cls, row: DatasetRowState) -> UiLiveOverviewItem:
        return UiLiveOverviewItem(
            label=row.name,
            status=row.status_prefix or row.orchestrator_state,
            detail=cls._overview_row_detail(row),
            severity=cls._overview_row_severity(row).value,
            source_surface_id=cls._state_declaration().surface_id,
            source_widget_id=DatasetListWidgetIdentity.require_value(),
        )

    @staticmethod
    def _overview_row_detail(row: DatasetRowState) -> str:
        parts = [
            f"initialized={row.initialized}",
            f"compiled={row.compiled}",
            f"active={row.execution_active}",
        ]
        if row.runtime_percent is not None:
            parts.append(f"progress={row.runtime_percent:.1f}%")
        if row.terminal_status is not None:
            parts.append(f"terminal={row.terminal_status}")
        if row.debug_phase is not None:
            parts.append(f"debug={row.debug_phase}")
        return " ".join(parts)

    @staticmethod
    def _overview_row_severity(row: DatasetRowState) -> UiLiveOverviewSeverity:
        if row.terminal_status == ExecutionFailed.name:
            return UiLiveOverviewSeverity.ERROR
        if row.execution_active or row.queue_position is not None:
            return UiLiveOverviewSeverity.WARNING
        return UiLiveOverviewSeverity.INFO

    def _revision_parts(
        self,
        state: UiDatasetListState,
        selection_mode: str,
    ) -> tuple[object, ...]:
        del selection_mode
        row_parts = tuple(self._row_revision_part(row) for row in state.rows)
        return (
            state.selection_mode,
            state.manager_execution_state,
            state.selected_scope_ids,
            row_parts,
        )

    @staticmethod
    def _row_revision_part(row: DatasetRowState) -> tuple:
        return (
            row.scope_id,
            row.selected,
            row.initialized,
            row.compiled,
            row.init_pending,
            row.compile_pending,
            row.execution_active,
            row.status_prefix,
            row.orchestrator_state,
            row.execution_id,
            row.terminal_status,
            row.runtime_state,
            row.runtime_percent,
            row.queue_position,
        )


class DatasetManagerBridgeProviderSet(UiBridgeProviderSetABC):
    """Register all DatasetManager surfaces with a UI bridge registry."""

    registry_key = DatasetListWidgetIdentity.require_value()
    widget_class: ClassVar[type[ArrayPipeDatasetManagerWidget]] = (
        ArrayPipeDatasetManagerWidget
    )
    state_surface_provider_class: ClassVar[type[DatasetManagerStateSurfaceProvider]] = (
        DatasetManagerStateSurfaceProvider
    )
    live_measurements_provider_class: ClassVar[
        type[LiveMeasurementsStateSurfaceProvider]
    ] = LiveMeasurementsStateSurfaceProvider
    actions_title: ClassVar[str] = "Dataset manager actions"

    def __init__(self, manager, *, execution_service=None) -> None:
        self._manager = manager
        self._execution_service = execution_service

    @classmethod
    def for_main_window(cls, main_window) -> DatasetManagerBridgeProviderSet:
        return cls(
            main_window.dataset_manager_widget,
            execution_service=UiCodeDocumentExecutionService(
                UiCodeDocumentSourcePolicy(main_window.function_catalog_service)
            ),
        )

    def _register_extra_providers(self, context: UiBridgeRegistrationContext) -> None:
        """Optional hook for subclass domain providers (e.g. live measurements)."""
        del context

    def register(self, context: UiBridgeRegistrationContext) -> None:
        state_surface_id = dataset_manager_state_declaration(self.widget_class).surface_id
        context.registry.register_code_document_provider(
            DatasetManagerOrchestratorCodeDocumentProvider(
                self._manager,
                snapshot_provider=context.snapshot_provider,
                execution_service=self._execution_service,
            )
        )
        context.registry.register_state_surface_provider(
            self.state_surface_provider_class(
                self._manager,
                snapshot_provider=context.snapshot_provider,
            )
        )
        context.registry.register_state_surface_provider(
            self.live_measurements_provider_class(
                self._manager,
                snapshot_provider=context.snapshot_provider,
            )
        )
        self._register_extra_providers(context)
        context.registry.register_action_provider(
            SessionOperationActionProvider(
                identity=dataset_manager_action_provider_identity(self.actions_title),
                session=self._manager.session,
                operations=DatasetListView.operations,
                selection=self._manager.selection_scope_ids,
                related_state_surface_ids=lambda action_id: state_surface_ids_for_action(
                    self.widget_class.UI_STATE_SURFACE_DECLARATIONS, action_id
                ),
                workflow_status_surface_ids=(state_surface_id,),
            )
        )
