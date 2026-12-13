"""Domain-neutral UI-bridge state-surface DTOs: datasets, pipeline editor, debug session, live measurements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Self

from arraypipe.agent.dto.session import (
    DatasetExecutionLifecycleFields,
    DatasetRowState,
    PipelineStepState,
)
from arraypipe.authoring.session.operations import SessionOperation
from arraypipe.authoring.session.operations.datasets import DatasetWorkflowOperation
from arraypipe.authoring.ui_identities import (
    DatasetListStateSurfaceIdentity,
    PipelineDebugToolbarWidgetIdentity,
)
from arraypipe.debug.debug_view_models import DebugCursorFields
from arraypipe.debug.pipeline_debug_actions import ActionIdLabelMixin
from arraypipe.progress.types import ProgressIdentity
from arraypipe.session.live_measurements import UiLiveMeasurementEntryState

from formbridge.bridge.dto import (
    UiActionCatalog,
    UiActionInvokeResult,
    UiBridgeConfirmationRequirement,
    UiBridgeConfirmationRequirementCarrier,
    UiCodeDocumentCurrentRevision,
    UiCurrentSnapshotState,
    UiLiveOverviewItem,
    UiLiveOverviewSeverity,
    UiMutationRequestToken,
    UiMutationRequestTokenCarrier,
    UiStateSurfaceEnvelope,
)
from formbridge.contracts import (
    AGENT_PARAMETER_DESCRIPTION_METADATA_KEY,
    AGENT_PARAMETER_PRODUCER_OUTPUT_CONTRACT_METADATA_KEY,
    AgentCliRequest,
    AgentError,
    AgentWarning,
)
from formbridge.selection import SelectedScopeIdsArgument, SelectedScopeIdsCarrier
from python_introspect import JsonObject


@dataclass(frozen=True, kw_only=True)
class ArrayPipeUiStateSurfaceState(
    UiStateSurfaceEnvelope,
    UiCodeDocumentCurrentRevision,
    UiCurrentSnapshotState,
    SelectedScopeIdsCarrier,
    ABC,
):
    """Shared envelope base for pollable ArrayPipe UI-bridge state DTOs."""

    __slots__ = ()

    object_state_token: int

    @classmethod
    @abstractmethod
    def unavailable(cls, **envelope: Any) -> Self: ...


@dataclass(frozen=True, slots=True)
class UiDatasetListState(ArrayPipeUiStateSurfaceState):
    manager_execution_state: str
    rows: tuple[DatasetRowState, ...]

    @classmethod
    def unavailable(cls, **envelope: Any) -> Self:
        return cls(
            manager_execution_state="unknown",
            rows=(),
            **envelope,
        )

    def for_state_changed_by(self, owner) -> bool:
        """Handle state presence for WorkflowPollBaseline.changed_by."""
        return self.current_revision_token is not None and self.current_revision_token != owner.revision_token or self.object_state_token != owner.object_state_token


@dataclass(frozen=True, slots=True)
class UiLiveMeasurementsState(ArrayPipeUiStateSurfaceState):
    """Bounded live measurement tables retained by the running dataset list."""

    retained_entry_count: int
    visible_entry_count: int
    total_row_count: int
    latest_sequence_id: int | None
    entries: tuple[UiLiveMeasurementEntryState, ...]

    @classmethod
    def unavailable(cls, **envelope: Any) -> Self:
        return cls(
            retained_entry_count=0,
            visible_entry_count=0,
            total_row_count=0,
            latest_sequence_id=None,
            entries=(),
            **envelope,
        )


@dataclass(frozen=True, kw_only=True)
class ObjectStateTokenDatasetScopeIdMixin(ArrayPipeUiStateSurfaceState, ABC):
    """Shared dataset- and pipeline-scoped UI state surface base."""

    __slots__ = ()

    current_dataset_scope_id: str | None
    pipeline_scope_id: str | None


@dataclass(frozen=True, slots=True)
class UiPipelineEditorState(ObjectStateTokenDatasetScopeIdMixin):
    steps: tuple[PipelineStepState, ...]

    @classmethod
    def unavailable(cls, **envelope: Any) -> Self:
        return cls(
            current_dataset_scope_id=None,
            pipeline_scope_id=None,
            steps=(),
            **envelope,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class UiDebugActionState(ActionIdLabelMixin, SelectedScopeIdsCarrier):
    placement: str
    disabled_error: AgentError | None = None

    def for_action_action_line(self):
        """Handle action presence for PipelineDebugSessionStateSurfaceRenderer._action_line."""
        return '' if self.disabled_error is None else f' disabled={self.disabled_error.code}'

    for_action_overview_sections: ClassVar[bool] = False

    def for_action_revision_token(self):
        """Handle action presence for PipelineDebugSessionStateSurfaceProvider._revision_token."""
        return None if self.disabled_error is None else self.disabled_error.code

    @classmethod
    def classified(cls, action_id: str, label: str, placement: str, enabled: bool, side_effects: tuple[str, ...], confirmation_required: bool, requires_active_debug_session: bool, disabled_error: AgentError | None = None, *, selection_mode: str | None = None, selected_scope_ids: tuple[str, ...] = ()) -> UiDebugActionState:
        return (
            ForActionOverviewSectionsUiDebugActionState(action_id=action_id, label=label, placement=placement, enabled=enabled, side_effects=side_effects, confirmation_required=confirmation_required, requires_active_debug_session=requires_active_debug_session, disabled_error=disabled_error, selection_mode=selection_mode, selected_scope_ids=selected_scope_ids)
            if disabled_error is not None
            else cls(action_id=action_id, label=label, placement=placement, enabled=enabled, side_effects=side_effects, confirmation_required=confirmation_required, requires_active_debug_session=requires_active_debug_session, disabled_error=disabled_error, selection_mode=selection_mode, selected_scope_ids=selected_scope_ids)
        )

    def when_for_action_overview_sections(self):
        """Handle for_action_overview_sections branch on UiDebugActionState."""
        return ()


@dataclass(frozen=True, slots=True)
class ForActionOverviewSectionsUiDebugActionState(UiDebugActionState):
    """UiDebugActionState subtype where for_action_overview_sections holds."""

    for_action_overview_sections = True

    def when_for_action_overview_sections(self):
        return (self,)


@dataclass(frozen=True, slots=True, kw_only=True)
class UiDebugCursorState(DebugCursorFields):
    dirty: bool = False


@dataclass(frozen=True, kw_only=True)
class UiDebugSessionIdentityCarrier:
    debug_session_id: str


@dataclass(frozen=True, kw_only=True)
class UiDebugSnapshotStoreRefCarrier:
    snapshot_store_ref: str | None
    snapshot_store_backend: str | None


@dataclass(frozen=True, kw_only=True)
class UiDebugRuntimeSnapshotFields(
    UiDebugSessionIdentityCarrier,
    UiDebugSnapshotStoreRefCarrier,
):
    """Shared debug session, snapshot store, callable name, and snapshot id."""

    callable_name: str | None
    snapshot_id: str | None


@dataclass(frozen=True, kw_only=True)
class UiDebugAxisCursorSnapshotFields(UiDebugSnapshotStoreRefCarrier):
    """Shared axis, snapshot store, and optional debug cursor."""

    axis_id: str | None
    cursor: UiDebugCursorState | None


@dataclass(frozen=True, slots=True, kw_only=True)
class UiDebugTerminalSummaryState(
    UiDebugRuntimeSnapshotFields,
    UiDebugAxisCursorSnapshotFields,
):
    dataset_scope_id: str
    terminal_status: str
    command_type: str | None
    step_name: str | None
    completed_at_unix: float | None

    def for_summary_terminal_summary_detail(self, parts) -> None:
        """Handle summary presence for PipelineDebugSessionStateSurfaceProvider._terminal_summary_detail."""
        if self.step_name is not None:
            parts.append(f'step={self.step_name}')
        if self.callable_name is not None:
            parts.append(f'callable={self.callable_name}')


@dataclass(frozen=True, slots=True)
class UiProgressIdentityState(ProgressIdentity):
    """UI-bridge projection of one progress work identity."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UiDebugRuntimeFrameState(UiDebugRuntimeSnapshotFields):
    progress_identity: UiProgressIdentityState
    cursor: UiDebugCursorState
    event_type: str
    step_name: str
    timestamp: float

    def revision_parts(self) -> tuple[object, ...]:
        """Return the revision-token fields for this debug runtime frame."""
        return (
            self.debug_session_id,
            self.progress_identity.execution_id,
            self.progress_identity.subject_id,
            self.progress_identity.axis_id,
            self.progress_identity.step_name,
            self.cursor.step_index,
            self.cursor.step_scope_id,
            self.cursor.group_key,
            self.cursor.invocation_key,
            self.cursor.pattern_group_identity,
            self.event_type,
            self.step_name,
            self.callable_name,
            self.snapshot_id,
            self.snapshot_store_ref,
            self.snapshot_store_backend,
            self.timestamp,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class UiPipelineDebugSessionState(
    DatasetExecutionLifecycleFields,
    UiDebugAxisCursorSnapshotFields,
    ObjectStateTokenDatasetScopeIdMixin,
):
    manager_execution_state: str
    phase: str
    active_session_id: str | None
    selected_source_group: str | None
    terminal_summary: UiDebugTerminalSummaryState | None
    actions: tuple[UiDebugActionState, ...]
    current_frame: UiDebugRuntimeFrameState | None = None
    last_frame: UiDebugRuntimeFrameState | None = None

    @classmethod
    def unavailable(cls, **envelope: Any) -> Self:
        return cls(
            current_dataset_scope_id=None,
            pipeline_scope_id=None,
            manager_execution_state="unknown",
            initialized=False,
            compiled=False,
            phase="unavailable",
            active_session_id=None,
            execution_id=None,
            axis_id=None,
            selected_source_group=None,
            snapshot_store_ref=None,
            snapshot_store_backend=None,
            terminal_status=None,
            cursor=None,
            terminal_summary=None,
            actions=(),
            **envelope,
        )

    def for_state_overview_sections(self, items, owner) -> None:
        """Handle state presence for PipelineDebugSessionStateSurfaceProvider.overview_sections."""
        if self.terminal_summary is not None:
            items.append(UiLiveOverviewItem(label='terminal debug session', status=self.terminal_summary.terminal_status, detail=owner._terminal_summary_detail(self), severity=UiLiveOverviewSeverity.WARNING.value, source_surface_id=owner.identity.surface_id, source_widget_id=PipelineDebugToolbarWidgetIdentity.require_value()))

    def cursor_revision_parts(self) -> tuple[object, ...] | None:
        """Return the cursor revision-token tuple when a debug cursor is active."""
        if self.cursor is None:
            return None
        return (
            self.cursor.step_index,
            self.cursor.step_scope_id,
            self.cursor.group_key,
            self.cursor.invocation_key,
            self.cursor.pattern_group_identity,
            self.cursor.dirty,
        )

    def terminal_summary_revision_parts(self) -> tuple[object, ...] | None:
        """Return the terminal-summary revision-token tuple when present."""
        if self.terminal_summary is None:
            return None
        return (
            self.terminal_summary.debug_session_id,
            self.terminal_summary.terminal_status,
            self.terminal_summary.command_type,
            self.terminal_summary.axis_id,
            self.terminal_summary.snapshot_id,
            self.terminal_summary.snapshot_store_ref,
            self.terminal_summary.snapshot_store_backend,
            self.terminal_summary.step_name,
            self.terminal_summary.callable_name,
            self.terminal_summary.completed_at_unix,
        )

    def current_frame_revision_parts(self) -> tuple[object, ...] | None:
        """Return the current-frame revision-token tuple when present."""
        return None if self.current_frame is None else self.current_frame.revision_parts()

    def last_frame_revision_parts(self) -> tuple[object, ...] | None:
        """Return the last-frame revision-token tuple when present."""
        return None if self.last_frame is None else self.last_frame.revision_parts()


def _dataset_workflow_enum() -> type[Enum]:
    """The dataset workflow operations, as a wire enum of operation ids."""
    members = {
        operation.workflow_name: operation.operation_id
        for operation in SessionOperation.all()
        if issubclass(operation, DatasetWorkflowOperation)
    }
    return Enum("UiSelectedDatasetWorkflowKind", members, type=str)


UiSelectedDatasetWorkflowKind = _dataset_workflow_enum()


@dataclass(frozen=True, slots=True)
class UiSelectedDatasetWorkflowRequest(
    SelectedScopeIdsCarrier,
    UiBridgeConfirmationRequirementCarrier,
    UiMutationRequestTokenCarrier,
    AgentCliRequest,
):
    workflow: UiSelectedDatasetWorkflowKind
    observed_selection_revision_token: str | None = field(
        default=None,
        metadata={
            AGENT_PARAMETER_DESCRIPTION_METADATA_KEY: (
                "Action-selection revision returned as selection_revision_token by "
                "the action-catalog producer for the same selected-dataset workflow; "
                "do not pass a dataset-manager state revision token."
            ),
            AGENT_PARAMETER_PRODUCER_OUTPUT_CONTRACT_METADATA_KEY: UiActionCatalog,
        },
    )

    @classmethod
    def from_fields(
        cls,
        *,
        workflow: UiSelectedDatasetWorkflowKind,
        target_scope_ids: list[str] | None = None,
        observed_selection_revision_token: str | None = None,
        request_token: str | None = None,
        require_confirmation: bool = False,
    ) -> UiSelectedDatasetWorkflowRequest:
        selected_scope_ids = SelectedScopeIdsArgument.from_optional_iterable(
            target_scope_ids
        )
        return cls(
            workflow=workflow,
            selected_scope_ids=selected_scope_ids.selected_scope_ids,
            observed_selection_revision_token=observed_selection_revision_token,
            request_token=UiMutationRequestToken(value=request_token),
            confirmation_requirement=UiBridgeConfirmationRequirement.from_flag(
                require_confirmation
            ),
        )

    def as_tool_arguments(self) -> JsonObject:
        """Project the declared workflow factory fields to MCP arguments."""
        return {
            "workflow": self.workflow.value,
            "target_scope_ids": list(self.selected_scope_ids),
            "observed_selection_revision_token": (
                self.observed_selection_revision_token
            ),
            "request_token": self.request_token.value,
            "require_confirmation": self.confirmation_is_required(),
        }


@dataclass(frozen=True, slots=True)
class UiSelectedDatasetWorkflowResult:
    schema_version: str
    workflow: UiSelectedDatasetWorkflowKind
    action_result: UiActionInvokeResult
    state_surface_id: str = DatasetListStateSurfaceIdentity.require_value()
    errors: tuple[AgentError, ...] = ()
    warnings: tuple[AgentWarning, ...] = ()
