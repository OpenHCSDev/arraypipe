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
from arraypipe.qt.services.ui_bridge_pipeline_debug import (
    PipelineDebugSessionStateSurfaceProvider,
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
