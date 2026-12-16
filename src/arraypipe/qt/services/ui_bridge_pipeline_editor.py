"""PipelineEditor provider set for the PyQt UI bridge."""

from __future__ import annotations

from typing import ClassVar

from formbridge.bridge.contracts import (
    UiActionProviderIdentity,
    UiOwnedStateSurfaceDeclaration,
    UiStateSurfaceProviderIdentity,
    state_surface_declaration_for_identity,
    state_surface_ids_for_action,
)
from formbridge.bridge.registry import (
    UiBridgeProviderSetABC,
    UiBridgeRegistrationContext,
)
from formbridge.selection import SelectionScope

from arraypipe.agent.dto.ui_bridge import UiPipelineEditorState
from arraypipe.authoring.session.views import PipelineStepsView
from arraypipe.authoring.ui_identities import (
    PipelineEditorStateSurfaceIdentityDeclaration,
    PipelineEditorWidgetIdentity,
)
from arraypipe.qt.services.ui_bridge_session_actions import (
    SessionOperationActionProvider,
)
from arraypipe.qt.services.ui_bridge_state_surface import (
    ArrayPipeUiStateSurfaceProvider,
)
from arraypipe.qt.widgets.pipeline_editor import PipelineEditorWidget
import hashlib
from formbridge.bridge.contracts import (
    UiActionDispatch,
    UiActionProviderABC,
)
from formbridge.bridge.dto import (
    UiActionIdentity,
    UiActionInvokeRequest,
    UiActionSummary,
)
from objectstate.object_state import ObjectStateRegistry
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.authoring.ui_identities import (
    DatasetListStateSurfaceIdentity,
    PipelineDebugToolbarWidgetIdentity,
)
from arraypipe.qt.widgets.debug_toolbar import DebugToolbarWidget
from arraypipe.qt.widgets.shared.services.debug_session_projection import (
    DebugActionRenderModel,
    DebugToolbarActionProjector,
)
from arraypipe.agent.dto.ui_bridge import (
    UiDebugActionState,
    UiDebugCursorState,
    UiDebugRuntimeFrameState,
    UiDebugTerminalSummaryState,
    UiPipelineDebugSessionState,
    UiProgressIdentityState,
)
from arraypipe.authoring.ui_identities import (
    PipelineDebugSessionStateSurfaceIdentityDeclaration,
)
from arraypipe.progress.debug_projection import DebugRuntimeFrame
from formbridge.bridge.dto import (
    UiLiveOverviewItem,
    UiLiveOverviewMetric,
    UiLiveOverviewSection,
    UiLiveOverviewSeverity,
)
from formbridge.selection import AllItems


PIPELINE_DEBUG_SESSION_STATE_DECLARATION = state_surface_declaration_for_identity(
    DebugToolbarWidget.UI_STATE_SURFACE_DECLARATIONS,
    PipelineDebugSessionStateSurfaceIdentityDeclaration,
)


PIPELINE_DEBUG_SESSION_STATE_IDENTITY = UiStateSurfaceProviderIdentity.from_owner(
    PIPELINE_DEBUG_SESSION_STATE_DECLARATION,
    widget_declaration=DebugToolbarWidget.UI_BRIDGE_WIDGET_IDENTITY,
)


class PipelineDebugSessionStateSurfaceProvider(ArrayPipeUiStateSurfaceProvider):
    """Pollable PipelineEditor debug-session state backed by shared projection."""

    state_label: ClassVar[str] = "Debug session state"
    state_class: ClassVar[type[UiPipelineDebugSessionState]] = (
        UiPipelineDebugSessionState
    )
    supported_selection_modes: ClassVar[tuple[str, ...]] = (AllItems.name,)
    identity = PIPELINE_DEBUG_SESSION_STATE_IDENTITY

    @classmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration:
        return PIPELINE_DEBUG_SESSION_STATE_DECLARATION

    def _summary_counts(self) -> tuple[int, int]:
        target_scope_ids = self._target_scope_ids()
        return (len(target_scope_ids), 1 if target_scope_ids else 0)

    def _project_state(self, selection_mode: str) -> UiPipelineDebugSessionState:
        del selection_mode
        return self._state()

    def overview_sections(self) -> tuple[UiLiveOverviewSection, ...]:
        state = self._state()
        disabled_actions = tuple(_item for action in state.actions for _item in action.when_for_action_overview_sections())
        items = []
        state.for_state_overview_sections(items, self)
        items.extend(self._disabled_action_item(action) for action in disabled_actions)
        return (
            UiLiveOverviewSection(
                section_id=self.identity.surface_id,
                title=self.identity.title,
                summary=state.phase,
                metrics=(
                    UiLiveOverviewMetric(
                        key="phase",
                        label="phase",
                        value=state.phase,
                    ),
                    UiLiveOverviewMetric(
                        key="compiled",
                        label="compiled",
                        value=str(state.compiled),
                    ),
                    UiLiveOverviewMetric(
                        key="actions",
                        label="actions",
                        value=str(len(state.actions)),
                    ),
                    UiLiveOverviewMetric(
                        key="disabled",
                        label="disabled",
                        value=str(len(disabled_actions)),
                    ),
                ),
                items=tuple(items),
            ),
        )

    def _state(self) -> UiPipelineDebugSessionState:
        context = self._manager.debug_session_context()
        target = context.target
        session = context.active_session
        actions = tuple(self._action_state(model) for model in self._models())
        debug_projection = self._manager.debug_runtime_projection()
        current_frame = debug_projection.current_frame
        last_frame = debug_projection.last_frame
        return self._build_state(
            current_dataset_scope_id=(
                None if target is None else target.current_dataset_scope_id
            ),
            pipeline_scope_id=None if target is None else target.pipeline_scope_id,
            manager_execution_state=context.manager_execution_state.value,
            initialized=False if target is None else target.initialized,
            compiled=False if target is None else target.compiled,
            phase=context.phase.name,
            active_session_id=None if session is None else session.debug_session_id,
            execution_id=None if session is None else session.execution_id,
            axis_id=None if session is None else session.axis_id,
            selected_source_group=(
                None if session is None else session.selected_source_group
            ),
            snapshot_store_ref=None if session is None else session.snapshot_store_ref,
            snapshot_store_backend=(
                None if session is None else session.snapshot_store_backend
            ),
            terminal_status=None if target is None else target.terminal_status,
            cursor=(
                None
                if session is None
                else self._cursor_state(session.cursor, session.dirty_from_cursor)
            ),
            terminal_summary=self._terminal_summary_state(context),
            actions=actions,
            current_frame=(
                None
                if current_frame is None
                else self._runtime_frame_state(current_frame)
            ),
            last_frame=(
                None
                if last_frame is None
                else self._runtime_frame_state(last_frame)
            ),
            selected_scope_ids=self._target_scope_ids(),
        )

    def _models(self) -> tuple[DebugActionRenderModel, ...]:
        return DebugToolbarActionProjector.render_models(
            self._manager.debug_session_context()
        )

    @staticmethod
    def _terminal_summary_detail(state: UiPipelineDebugSessionState) -> str | None:
        summary = state.terminal_summary
        if summary is None:
            return None
        parts = [
            f"dataset={summary.dataset_scope_id}",
            f"command={summary.command_type}",
        ]
        summary.for_summary_terminal_summary_detail(parts)
        return " ".join(parts)

    @staticmethod
    def _disabled_action_item(action: UiDebugActionState) -> UiLiveOverviewItem:
        disabled = action.disabled_error
        return UiLiveOverviewItem(
            label=action.label,
            status=None if disabled is None else disabled.code,
            detail=None if disabled is None else disabled.message,
            severity=UiLiveOverviewSeverity.INFO.value,
            source_surface_id=PIPELINE_DEBUG_SESSION_STATE_IDENTITY.surface_id,
            source_widget_id=PipelineDebugToolbarWidgetIdentity.require_value(),
        )

    @classmethod
    def _action_state(cls, model: DebugActionRenderModel) -> UiDebugActionState:
        return UiDebugActionState.classified(
            action_id=model.action_id,
            label=model.label,
            placement=model.placement.name,
            enabled=model.enabled,
            side_effects=model.side_effects,
            confirmation_required=model.confirmation_required,
            requires_active_debug_session=model.requires_active_debug_session,
            disabled_error=(
                model.for_model_action_state()
            ),
            selected_scope_ids=model.target_scope_ids,
        )

    @staticmethod
    def _cursor_state(cursor, dirty_from_cursor) -> UiDebugCursorState | None:
        if cursor is None:
            return None
        return UiDebugCursorState(
            step_index=cursor.step_index,
            step_scope_id=cursor.step_scope_id,
            group_key=cursor.group_key,
            invocation_key=cursor.invocation_key,
            pattern_group_identity=cursor.pattern_group_identity,
            dirty=dirty_from_cursor == cursor,
        )

    def _terminal_summary_state(
        self,
        context,
    ) -> UiDebugTerminalSummaryState | None:
        summary = context.terminal_summary
        if summary is None:
            return None
        return UiDebugTerminalSummaryState(
            debug_session_id=summary.debug_session_id,
            dataset_scope_id=summary.subject_id,
            terminal_status=summary.terminal_status,
            command_type=summary.command_type_name,
            axis_id=summary.axis_id,
            snapshot_id=summary.snapshot_id,
            snapshot_store_ref=summary.snapshot_store_ref,
            snapshot_store_backend=summary.snapshot_store_backend,
            step_name=summary.step_name,
            callable_name=summary.callable_name,
            cursor=self._cursor_state(summary.cursor, None),
            completed_at_unix=summary.completed_at_unix,
        )

    @classmethod
    def _runtime_frame_state(
        cls,
        frame: DebugRuntimeFrame,
    ) -> UiDebugRuntimeFrameState:
        record = frame.record
        identity = record.progress_identity
        context = record.context
        cursor_state = cls._cursor_state(context.cursor, None)
        if cursor_state is None:
            raise ValueError("Debug runtime frame cursor projection is required.")
        return UiDebugRuntimeFrameState(
            debug_session_id=context.debug_session_id,
            snapshot_store_ref=context.snapshot_store_ref,
            snapshot_store_backend=context.snapshot_store_backend,
            progress_identity=UiProgressIdentityState(
                execution_id=identity.execution_id,
                subject_id=identity.subject_id,
                axis_id=identity.axis_id,
                step_name=identity.step_name,
            ),
            cursor=cursor_state,
            event_type=context.event_type.name,
            step_name=record.step_name,
            callable_name=record.callable_name,
            snapshot_id=context.snapshot_id,
            timestamp=record.event.timestamp,
        )

    def _target_scope_ids(self) -> tuple[str, ...]:
        return DebugToolbarActionProjector.target_scope_ids(
            self._manager.debug_session_context()
        )

    def _revision_parts(
        self,
        state: UiPipelineDebugSessionState,
        selection_mode: str,
    ) -> tuple[object, ...]:
        action_parts = tuple(
            (
                action.action_id,
                action.enabled,
                action.for_action_revision_token(),
                action.selected_scope_ids,
            )
            for action in state.actions
        )
        cursor_parts = state.cursor_revision_parts()
        return (
            selection_mode,
            state.current_dataset_scope_id,
            state.pipeline_scope_id,
            state.manager_execution_state,
            state.initialized,
            state.compiled,
            state.phase,
            state.active_session_id,
            state.execution_id,
            state.axis_id,
            state.selected_source_group,
            state.snapshot_store_ref,
            state.snapshot_store_backend,
            state.terminal_status,
            cursor_parts,
            state.terminal_summary_revision_parts(),
            state.current_frame_revision_parts(),
            state.last_frame_revision_parts(),
            action_parts,
        )


PIPELINE_EDITOR_ACTIONS_TITLE = "Pipeline editor actions"
PIPELINE_EDITOR_WIDGET_ID = PipelineEditorWidgetIdentity.require_value()
PIPELINE_EDITOR_STATE_DECLARATION = state_surface_declaration_for_identity(
    PipelineEditorWidget.UI_STATE_SURFACE_DECLARATIONS,
    PipelineEditorStateSurfaceIdentityDeclaration,
)
PIPELINE_EDITOR_STATE_IDENTITY = UiStateSurfaceProviderIdentity.from_owner(
    PIPELINE_EDITOR_STATE_DECLARATION,
    widget_declaration=PipelineEditorWidget.UI_BRIDGE_WIDGET_IDENTITY,
)


class PipelineEditorStateSurfaceProvider(ArrayPipeUiStateSurfaceProvider):
    """Pollable PipelineEditor state backed by shared manager widget hooks."""

    state_label: ClassVar[str] = "PipelineEditor state"
    state_class: ClassVar[type[UiPipelineEditorState]] = UiPipelineEditorState
    identity = PIPELINE_EDITOR_STATE_IDENTITY

    @classmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration:
        return PIPELINE_EDITOR_STATE_DECLARATION

    def _summary_counts(self) -> tuple[int, int]:
        return (
            len(self._manager.get_selected_items()),
            len(self._manager.STATE_BINDING.items(self._manager)),
        )

    def _project_state(self, selection_mode: str) -> UiPipelineEditorState:
        selected = self._manager.selected_step_scope_ids()
        view = PipelineStepsView.state_of(
            self._manager.session, self._manager.current_dataset, selected
        )
        scope = SelectionScope.named(selection_mode)
        steps = tuple(step for step in view.steps if scope.keeps(step.selected))
        return self._build_state(
            current_dataset_scope_id=view.scope_id,
            pipeline_scope_id=view.pipeline_scope_id,
            steps=steps,
            selected_scope_ids=selected,
        )

    def _revision_parts(
        self,
        state: UiPipelineEditorState,
        selection_mode: str,
    ) -> tuple[object, ...]:
        step_parts = tuple(
            (
                step.step_scope_id,
                step.index,
                step.name,
                step.enabled,
                step.selected,
                step.dirty,
                step.default_diff,
                step.debug_pause,
                step.function_names,
                step.function_ids,
            )
            for step in state.steps
        )
        return (
            selection_mode,
            state.current_dataset_scope_id,
            state.pipeline_scope_id,
            state.selected_scope_ids,
            step_parts,
        )

class PipelineEditorBridgeProviderSet(UiBridgeProviderSetABC):
    """Register PipelineEditor surfaces with a UI bridge registry."""

    registry_key = PIPELINE_EDITOR_WIDGET_ID

    def __init__(self, manager) -> None:
        self._manager = manager

    @classmethod
    def for_main_window(cls, main_window) -> PipelineEditorBridgeProviderSet:
        return cls(main_window.pipeline_editor_widget)

    def register(self, context: UiBridgeRegistrationContext) -> None:
        context.registry.register_state_surface_provider(
            PipelineEditorStateSurfaceProvider(
                self._manager,
                snapshot_provider=context.snapshot_provider,
            )
        )
        context.registry.register_state_surface_provider(
            PipelineDebugSessionStateSurfaceProvider(
                self._manager,
                snapshot_provider=context.snapshot_provider,
            )
        )
        context.registry.register_action_provider(
            SessionOperationActionProvider(
                identity=UiActionProviderIdentity.from_widget_declaration(
                    PipelineEditorWidgetIdentity,
                    title=PIPELINE_EDITOR_ACTIONS_TITLE,
                ),
                session=self._manager.session,
                operations=PipelineStepsView.operations,
                selection=self._manager.selected_step_scope_ids,
                related_state_surface_ids=lambda action_id: state_surface_ids_for_action(
                    PipelineEditorWidget.UI_STATE_SURFACE_DECLARATIONS, action_id
                ),
            )
        )
        context.registry.register_action_provider(
            PipelineDebugToolbarActionProvider(self._manager)
        )


PIPELINE_DEBUG_TOOLBAR_ACTIONS_TITLE = "Pipeline debug toolbar actions"


DATASET_LIST_STATE_SURFACE_ID = (
    DatasetListStateSurfaceIdentity.require_value()
)


PIPELINE_DEBUG_TOOLBAR_WIDGET_ID = PipelineDebugToolbarWidgetIdentity.require_value()


class PipelineDebugToolbarActionProvider(UiActionProviderABC):
    """Expose declared debug-toolbar controls through the UI bridge."""

    identity = UiActionProviderIdentity.from_widget_declaration(
        PipelineDebugToolbarWidgetIdentity,
        title=PIPELINE_DEBUG_TOOLBAR_ACTIONS_TITLE,
    )

    def __init__(self, manager) -> None:
        self._manager = manager

    def action_ids(self) -> tuple[str, ...]:
        return tuple(
            declaration.action_id()
            for declaration in DebugToolbarActionProjector.declarations()
        )

    def summary(self, action_id: str) -> UiActionSummary:
        model = self._model(action_id)
        enabled, disabled_error = model.action_availability()
        return UiActionSummary(
            schema_version=SCHEMA_VERSION,
            identity=UiActionIdentity(
                widget_id=self.identity.widget_id,
                action_id=action_id,
            ),
            title=model.label,
            enabled=enabled,
            disabled_error=disabled_error,
            invocation_mode="sync",
            side_effects=model.side_effects,
            confirmation_required=model.confirmation_required,
            selection_mode="current_pipeline",
            current_selection_count=len(model.target_scope_ids),
            target_scope_ids=model.target_scope_ids,
            selection_revision_token=self._selection_revision_token(),
            related_state_surface_ids=self._related_state_surface_ids(action_id),
        )

    def dispatch(self, request: UiActionInvokeRequest) -> UiActionDispatch:
        event_sequence = self._manager.session.event_log.last_sequence
        self._model(request.action_id).declaration.invoke(self._manager.debug_workflow)
        return UiActionDispatch(event_sequence=event_sequence)

    def workflow_status_surface_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    DATASET_LIST_STATE_SURFACE_ID,
                    *(
                        declaration.surface_id
                        for declaration in self._owner_surface_declarations()
                    ),
                )
            )
        )

    @staticmethod
    def _owner_surface_declarations():
        return (
            *PipelineEditorWidget.UI_STATE_SURFACE_DECLARATIONS,
            *DebugToolbarWidget.UI_STATE_SURFACE_DECLARATIONS,
        )

    @classmethod
    def _related_state_surface_ids(cls, action_id: str) -> tuple[str, ...]:
        owner_surface_ids = state_surface_ids_for_action(
            cls._owner_surface_declarations(),
            action_id,
        )
        return tuple(
            dict.fromkeys((DATASET_LIST_STATE_SURFACE_ID, *owner_surface_ids))
        )

    def _models(self) -> tuple[DebugActionRenderModel, ...]:
        return DebugToolbarActionProjector.render_models(
            self._manager.debug_session_context()
        )

    def _model(self, action_id: str) -> DebugActionRenderModel:
        for model in self._models():
            if model.action_id == action_id:
                return model
        raise ValueError(f"Debug toolbar action is not declared: {action_id!r}")

    def _selection_revision_token(self) -> str:
        models = self._models()
        parts = (
            self.identity.widget_id,
            tuple(
                (
                    model.action_id,
                    model.enabled,
                    (
                        model.for_model_selection_revision_token()
                    ),
                    model.target_scope_ids,
                )
                for model in models
            ),
            ObjectStateRegistry.get_token(),
        )
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()
