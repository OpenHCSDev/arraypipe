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
from arraypipe.qt.services.ui_bridge_session_actions import (
    SessionOperationActionProvider,
)
from arraypipe.qt.services.ui_bridge_state_surface import (
    SelectionScopedUiStateSurfaceProvider,
)
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
import hashlib
from formbridge.bridge.contracts import (
    APPLY_TIME_TRAVEL_OPT_IN_GUARD,
    CONFIRMATION_REQUIRED_GUARD,
    STALE_CODE_DOCUMENT_REVISION_ERROR,
    SnapshotBackedUiCodeDocumentProviderABC,
    UiBridgeGuardPolicy,
    UiBridgeSnapshotProviderABC,
    UiCodeDocumentProviderIdentity,
)
from formbridge.bridge.dto import (
    UiCodeDocument,
    UiCodeDocumentApplyRequest,
    UiCodeDocumentApplyResult,
    UiCodeDocumentRequest,
    UiCodeDocumentSummary,
    UiCodeDocumentValidationRequest,
    UiCodeDocumentValidationResult,
    UiMutationReceipt,
)
from formbridge.bridge.in_process import (
    UiCodeDocumentApplyLabel,
    UiCodeDocumentValidationError,
)
from formbridge.contracts import AgentError
from formbridge.selection import SelectedItems
from objectstate.object_state import ObjectStateRegistry
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.authoring.ui_identities import DatasetListCodeDocumentIdentity
from arraypipe.session.dataset_document import (
    AllDatasetDocumentScope,
    DatasetDocumentScope,
)

from arraypipe.agent.dto.ui_bridge import UiLiveMeasurementsState
from arraypipe.authoring.ui_identities import DatasetLiveMeasurementsStateSurfaceIdentity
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



_UI_DOCUMENT_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
    SyntaxError,
)

ORCHESTRATOR_DOCUMENT_TITLE = "Dataset manager orchestrator config"

PYTHON_MIME_TYPE = "text/x-python"

DATASET_MANAGER_ORCHESTRATOR_IDENTITY = UiCodeDocumentProviderIdentity.from_declaration(
    DatasetListCodeDocumentIdentity,
    title=ORCHESTRATOR_DOCUMENT_TITLE,
)

DATASET_MANAGER_CODE_DOCUMENT_ID = DatasetListCodeDocumentIdentity.require_value()


def bind_snapshot_backed_provider(
    provider,
    manager,
    *,
    snapshot_provider: UiBridgeSnapshotProviderABC,
) -> None:
    """Bind shared state for providers that publish snapshot-backed data."""
    provider._manager = manager
    provider._snapshot_provider = snapshot_provider


class DatasetManagerOrchestratorCodeDocumentProvider(
    SnapshotBackedUiCodeDocumentProviderABC,
):
    """Dataset-manager orchestrator config provider backed by code mode."""

    identity = DATASET_MANAGER_ORCHESTRATOR_IDENTITY

    def __init__(
        self,
        manager,
        *,
        snapshot_provider: UiBridgeSnapshotProviderABC,
        execution_service: UiCodeDocumentExecutionService | None = None,
    ) -> None:
        bind_snapshot_backed_provider(
            self,
            manager,
            snapshot_provider=snapshot_provider,
        )
        self._execution_service = execution_service or UiCodeDocumentExecutionService()

    def summary(self) -> UiCodeDocumentSummary:
        selected_count = len(self._manager.get_selected_items())
        total_count = len(self._manager.datasets)
        return UiCodeDocumentSummary(
            schema_version=SCHEMA_VERSION,
            identity=self.identity.as_document_identity(),
            title=self.identity.title,
            widget_id=self.identity.widget_id,
            readable=True,
            writable=True,
            supported_selection_modes=("selected", "all"),
            current_selection_count=selected_count,
            total_scope_count=total_count,
        )

    def read(self, request: UiCodeDocumentRequest) -> UiCodeDocument:
        selection_mode = request.resolved_selection_mode(SelectedItems)
        if (
            selection_mode == SelectedItems.name
            and not self._manager.get_selected_items()
        ):
            return self._document_error(
                request,
                (
                    AgentError(
                        code="no_selection",
                        message="No dataset rows are selected.",
                        hint=(
                            "Select a dataset in the UI or request "
                            "selection_mode='all' explicitly."
                        ),
                    ),
                ),
            )
        try:
            context = self._manager.dataset_document(
                SelectionScope.named(selection_mode), clean_mode=request.clean
            )
        except _UI_DOCUMENT_ERRORS as exc:
            return self._document_error(
                request,
                (AgentError.from_exception("ui_code_document_read_failed", exc),),
            )

        return self._build_document(
            source=context.source,
            selection_mode=selection_mode,
            selected_scope_ids=context.selected_scope_ids,
        )

    def validate(
        self,
        request: UiCodeDocumentValidationRequest,
    ) -> UiCodeDocumentValidationResult:
        try:
            result = self._execution_service.validate_source(
                request.source,
                self._manager.code_document_operations(AllDatasetDocumentScope()),
            )
        except UiCodeDocumentValidationError as exc:
            return UiCodeDocumentValidationResult(
                schema_version=SCHEMA_VERSION,
                document_id=request.document_id,
                valid=False,
                errors=exc.errors,
            )
        except _UI_DOCUMENT_ERRORS as exc:
            return UiCodeDocumentValidationResult(
                schema_version=SCHEMA_VERSION,
                document_id=request.document_id,
                valid=False,
                errors=(
                    AgentError.from_exception(
                        "ui_code_document_validation_failed", exc
                    ),
                ),
            )

        return UiCodeDocumentValidationResult(
            schema_version=SCHEMA_VERSION,
            document_id=request.document_id,
            valid=True,
            normalized_scope_ids=result.dataset_paths,
        )

    def apply(self, request: UiCodeDocumentApplyRequest) -> UiCodeDocumentApplyResult:
        guard_error = self._apply_guard_policy(request).first_error()
        if guard_error is not None:
            return self._apply_error(request, guard_error)

        current_revision = self._snapshot_provider.revision_token(
            self.identity.revision_key
        )
        if request.base_revision_token != current_revision:
            return self._apply_error(
                request,
                STALE_CODE_DOCUMENT_REVISION_ERROR,
            )

        try:
            operations = self._manager.code_document_operations(
                DatasetDocumentScope.from_carrier(
                    request,
                    default=AllItems,
                )
            )
            result = self._execution_service.validate_source(request.source, operations)
            operations.pre_code_execution()
            ObjectStateRegistry.ensure_baseline_snapshot()
            pre_snapshot = self._snapshot_provider.current_snapshot()
            pre_head_id = self._snapshot_provider.current_branch_head_snapshot_id()
            label = UiCodeDocumentApplyLabel.resolve(request, self.identity).value
            with ObjectStateRegistry.atomic_success(label, result.mutation_scope):
                if not operations.apply_code_namespace(result.apply_namespace()):
                    raise ValueError("Code document payload was not applied.")
            operations.post_code_execution()
            post_head_id = self._snapshot_provider.current_branch_head_snapshot_id()
            if post_head_id == pre_head_id:
                return self._apply_error(
                    request,
                    AgentError(
                        code="snapshot_not_recorded",
                        message=(
                            "Applying the UI document did not record a new "
                            "ObjectState snapshot."
                        ),
                    ),
                )
            post_snapshot = self._snapshot_provider.current_snapshot()
            new_revision_token = self._snapshot_provider.revision_token(
                self.identity.revision_key
            )
            return UiCodeDocumentApplyResult(
                schema_version=SCHEMA_VERSION,
                document_id=request.document_id,
                applied=True,
                base_revision_token=request.base_revision_token,
                receipt=UiMutationReceipt.accepted_for(request.request_token),
                outcome="applied",
                new_revision_token=new_revision_token,
                current_revision_token=new_revision_token,
                current_snapshot=post_snapshot,
                undo_snapshot=pre_snapshot,
                pre_apply_snapshot=pre_snapshot,
                post_apply_snapshot=post_snapshot,
            )
        except UiCodeDocumentValidationError as exc:
            return self._apply_errors(request, exc.errors)
        except _UI_DOCUMENT_ERRORS as exc:
            return self._apply_error(
                request,
                AgentError.from_exception("ui_code_document_apply_failed", exc),
            )

    def _build_document(
        self,
        *,
        source: str,
        selection_mode: str,
        selected_scope_ids: tuple[str, ...] = (),
        errors: tuple[AgentError, ...] = (),
    ) -> UiCodeDocument:
        source_bytes = source.encode("utf-8")
        return UiCodeDocument(
            schema_version=SCHEMA_VERSION,
            summary=self.summary(),
            source=source,
            mime_type=PYTHON_MIME_TYPE,
            size_bytes=len(source_bytes),
            sha256=hashlib.sha256(source_bytes).hexdigest(),
            current_revision_token=self._snapshot_provider.revision_token(
                self.identity.revision_key
            ),
            current_snapshot=self._snapshot_provider.current_snapshot(),
            selection_mode=selection_mode,
            selected_scope_ids=selected_scope_ids,
            errors=errors,
        )

    def _document_error(
        self,
        request: UiCodeDocumentRequest,
        errors: tuple[AgentError, ...],
    ) -> UiCodeDocument:
        return self._build_document(
            source="",
            selection_mode=request.resolved_selection_mode(SelectedItems),
            errors=errors,
        )

    @staticmethod
    def _apply_guard_policy(
        request: UiCodeDocumentApplyRequest,
    ) -> UiBridgeGuardPolicy:
        return UiBridgeGuardPolicy(
            rules=(
                CONFIRMATION_REQUIRED_GUARD.bind(
                    lambda: request.confirmation_is_required(),
                ),
                APPLY_TIME_TRAVEL_OPT_IN_GUARD.bind(
                    lambda: (
                        ObjectStateRegistry.is_time_traveling()
                        and not request.apply_if_time_traveling
                    ),
                ),
            )
        )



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
