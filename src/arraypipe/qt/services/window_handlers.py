"""Generic ArrayPipe window factory registration for ScopeWindowRegistry."""

from __future__ import annotations

import logging
import re
from typing import ClassVar

from formbridge.bridge.identities import UiStableWindowIdentityDeclaration
from formbridge.services.service_registry import ServiceRegistry
from objectstate import ObjectStateRegistry, ScopeKey, set_global_config
from objectstate.object_state import ObjectState
from pyqt_reactive.services.scope_window_factory import (
    ScopeWindowCreationRequest,
    ScopeWindowRegistry,
)
from pyqt_reactive.windows.config_window import (
    ConfigSaveParticipant,
    ConfigWindowTabSpec,
)
from PySide6.QtWidgets import QWidget

from arraypipe.authoring.ui_identities import (
    GlobalConfigWindowIdentity,
    PipelineEditorWidgetIdentity,
)
from arraypipe.config.config_cache import save_global_config_sync
from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig
from arraypipe.qt.config import BaseUIConfig, save_ui_config_sync_for
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget
from arraypipe.qt.windows.config_window import ArrayPipeConfigWindow
from arraypipe.qt.windows.dual_editor_tabs import (
    FunctionPatternTab,
    StepSettingsTab,
)
from arraypipe.qt.windows.dual_editor_window import DualEditorWindow
from arraypipe.session.datasets import DATASET_LIST_SCOPE_ID
from arraypipe.session.pipeline_scope import PipelineScopeIdentity
from arraypipe.session.step_scopes import StepEditorScope
from arraypipe.steps.function_step import FunctionStep

logger = logging.getLogger(__name__)

ORCHESTRATOR_SCOPE_PATTERN = rf"^/(?!.*{re.escape(ScopeKey.SEPARATOR)}).*$"


def pipeline_scope_window_id(scope_id: str) -> str:
    """Resolve a Pipeline ObjectState scope to the embedded pipeline editor."""
    PipelineScopeIdentity.from_scope_id(scope_id)
    return PipelineEditorWidgetIdentity.require_value()


def global_config_window_scope_id(scope_id: str) -> str:
    """Resolve every config ObjectState route to the shared stable window id."""
    del scope_id
    return GlobalConfigWindowIdentity.require_value()


class ArrayPipeWindowCreationAuthority:
    """Nominal owner for ArrayPipe scope-to-window construction.

    Works out of the box with generic ArrayPipe widgets and ``BaseUIConfig``.
    Callers may pass ``dataset_manager_type`` and ``ui_config_type`` directly
    or override the class attributes on a subclass.
    """

    dataset_manager_type: ClassVar[type[QWidget]] = ArrayPipeDatasetManagerWidget
    ui_config_type: ClassVar[type[BaseUIConfig]] = BaseUIConfig
    global_config_window_identity: ClassVar[type[UiStableWindowIdentityDeclaration]] = (
        GlobalConfigWindowIdentity
    )

    def __init__(
        self,
        *,
        dataset_manager_type: type[QWidget] | None = None,
        ui_config_type: type[BaseUIConfig] | None = None,
    ) -> None:
        if dataset_manager_type is not None:
            self.dataset_manager_type = dataset_manager_type
        if ui_config_type is not None:
            self.ui_config_type = ui_config_type

    def save_ui_config(self, new_config: BaseUIConfig) -> bool:
        """Persist updated process UI configuration."""
        return save_ui_config_sync_for(new_config, self.ui_config_type)

    def create_global_config_window(
        self,
        request: ScopeWindowCreationRequest,
    ) -> QWidget | None:
        """Create GlobalPipelineConfig + UIConfig editor window."""
        dataset_manager = self._dataset_manager()
        if dataset_manager is None:
            raise RuntimeError(
                "GlobalPipelineConfig window creation requires the running dataset manager."
            )
        global_state = ObjectStateRegistry.get_by_scope("")
        if global_state is None:
            raise RuntimeError(
                "Application GlobalPipelineConfig ObjectState is not registered."
            )
        if type(global_state.saved_object) is not GlobalPipelineConfig:
            raise TypeError(
                "Application global ObjectState must contain GlobalPipelineConfig; "
                f"got {type(global_state.saved_object).__name__}."
            )

        ui_config_type = self.ui_config_type
        ui_scope_id = ui_config_type.object_state_scope_id()
        ui_state = ObjectStateRegistry.get_by_scope(ui_scope_id)
        if ui_state is None:
            raise RuntimeError(
                f"Application {ui_config_type.__name__} ObjectState is not registered."
            )
        if type(ui_state.saved_object) is not ui_config_type:
            raise TypeError(
                f"Application UI ObjectState must contain {ui_config_type.__name__}; "
                f"got {type(ui_state.saved_object).__name__}."
            )

        def handle_save(new_config: GlobalPipelineConfig) -> None:
            if not save_global_config_sync(new_config):
                raise RuntimeError("Failed to persist GlobalPipelineConfig.")
            if not self._emit_main_window_global_config_changed(new_config):
                set_global_config(GlobalPipelineConfig, new_config)
            logger.info("Global config saved via window")

        def handle_ui_save(new_config: BaseUIConfig) -> None:
            main_window = self._main_window()
            if main_window is None:
                raise RuntimeError(
                    f"{ui_config_type.__name__} save requires the running main window."
                )
            if not self.save_ui_config(new_config):
                raise RuntimeError(f"Failed to persist {ui_config_type.__name__}.")
            main_window.set_ui_config(new_config)
            logger.info("UI config saved via window")

        window = ArrayPipeConfigWindow(
            tabs=(
                ConfigWindowTabSpec(
                    state=global_state,
                    save_participant=ConfigSaveParticipant(
                        apply=handle_save,
                        rollback=handle_save,
                    ),
                    before_mutation=(
                        dataset_manager.session.require_definition_mutation_allowed
                    ),
                ),
                ConfigWindowTabSpec(
                    state=ui_state,
                    save_participant=ConfigSaveParticipant(
                        apply=handle_ui_save,
                        rollback=handle_ui_save,
                    ),
                    before_mutation=(
                        dataset_manager.session.require_definition_mutation_allowed
                    ),
                ),
            ),
            scope_id=UiStableWindowIdentityDeclaration.manager_scope_for_window_id(
                global_config_window_scope_id(request.scope_id)
            ),
            title_text=self.global_config_window_identity.require_title(),
        )
        self._show_window(window)
        return window

    def create_dataset_root_window(
        self,
        request: ScopeWindowCreationRequest,
    ) -> QWidget | None:
        """Root dataset list state - no window to create."""
        del request
        logger.debug("[WINDOW_FACTORY] Skipping window creation for root list scope")
        return None

    def create_dataset_config_window(
        self,
        request: ScopeWindowCreationRequest,
    ) -> QWidget | None:
        """Create PipelineConfig editor window for one dataset."""
        dataset_manager = self._dataset_manager()
        if dataset_manager is None:
            raise RuntimeError(
                "PipelineConfig window creation requires the running dataset manager."
            )
        scope_id = request.scope_id
        state = ObjectStateRegistry.get_by_scope(scope_id)
        if state is None:
            logger.warning("No orchestrator found for scope: %s", scope_id)
            return None
        if not state.has_delegate:
            logger.warning(
                "Scope %s is not an orchestrator config scope; got %s",
                scope_id,
                type(state.object_instance).__name__,
            )
            return None

        pipeline_config = state.saved_object
        if not PipelineConfig.matches_exact_delegate(pipeline_config):
            logger.warning(
                "Scope %s delegate is not PipelineConfig; got %s",
                scope_id,
                type(pipeline_config).__name__,
            )
            return None

        window = ArrayPipeConfigWindow(
            tabs=(
                ConfigWindowTabSpec(
                    state=state,
                    before_mutation=(
                        lambda: dataset_manager.session.require_definition_mutation_allowed(
                            scope_id
                        )
                    ),
                ),
            ),
            scope_id=scope_id,
        )
        self._show_window(window)
        return window

    def create_step_editor_window(
        self,
        request: ScopeWindowCreationRequest,
    ) -> QWidget | None:
        """Create DualEditorWindow for step or function scope."""
        scope_id = request.scope_id
        editor_scope = StepEditorScope.parse(scope_id)

        dataset_manager = self._dataset_manager()
        if dataset_manager is None:
            logger.warning("Could not find dataset manager for step editor")
            return None

        orchestrator = ObjectStateRegistry.get_object(editor_scope.dataset_scope)
        if not orchestrator:
            logger.warning(
                "No orchestrator found for dataset scope: %s",
                editor_scope.dataset_scope,
            )
            return None

        step = self._resolve_step(editor_scope, request.object_state)
        if step is None:
            logger.warning("Could not find step for scope: %s", scope_id)
            return None

        window = DualEditorWindow(
            step_data=step,
            is_new=False,
            orchestrator=orchestrator,
            step_index=editor_scope.step_token.index,
            dataset_scope=editor_scope.dataset_scope,
            compiled_artifact_inspection_provider=(
                dataset_manager.session.compiled_inspection
            ),
            before_mutation=(
                lambda: dataset_manager.session.require_definition_mutation_allowed(
                    editor_scope.dataset_scope
                )
            ),
            parent=None,
        )
        window.connect_session_events(dataset_manager.session)
        self._select_step_editor_tab(window, editor_scope)
        self._show_window(window)
        return window

    def _resolve_step(
        self,
        editor_scope: StepEditorScope,
        object_state: ObjectState | None,
    ) -> FunctionStep | None:
        """Resolve the owning FunctionStep from registered ObjectState scopes."""
        return editor_scope.when_is_function_scope(
            object_state,
            ObjectStateRegistry,
            self,
        )

    def _find_step_by_scope_id(
        self,
        dataset_scope: str,
        step_scope_id: str,
    ) -> FunctionStep | None:
        """Find a step through the pipeline state's declared step scopes."""
        pipeline_state = ObjectStateRegistry.get_by_scope(
            PipelineScopeIdentity.from_dataset_scope(dataset_scope).scope_id
        )
        if pipeline_state is None:
            logger.debug("No pipeline state for %s", dataset_scope)
            return None

        if "step_scope_ids" not in pipeline_state.parameters:
            step_scope_ids = []
        else:
            step_scope_ids = pipeline_state.parameters["step_scope_ids"]
        if step_scope_id not in step_scope_ids:
            logger.debug(
                "Step scope '%s' not found in %d registered steps",
                step_scope_id,
                len(step_scope_ids),
            )
            return None

        return StepEditorScope.function_step_at_scope(
            step_scope_id,
            ObjectStateRegistry,
        )

    def _select_step_editor_tab(
        self,
        window: DualEditorWindow,
        editor_scope: StepEditorScope,
    ) -> None:
        """Select the tab implied by the scope's nominal editor target."""
        state_for_tab_selection = ObjectStateRegistry.get_by_scope(
            editor_scope.scope_id
        )
        if state_for_tab_selection is not None:
            obj_instance = state_for_tab_selection.object_instance
            select_function_tab = (
                StepEditorScope.function_step_from_state(state_for_tab_selection)
                is None
            )
            logger.debug(
                "[TAB_SELECT] scope_id=%s, object_type=%s, select_function_tab=%s",
                editor_scope.scope_id,
                type(obj_instance).__name__,
                select_function_tab,
            )
        else:
            select_function_tab = editor_scope.is_function_scope
            logger.debug(
                "[TAB_SELECT] scope_id=%s, select_function_tab=%s from scope identity",
                editor_scope.scope_id,
                select_function_tab,
            )

        window.tab(
            FunctionPatternTab if select_function_tab else StepSettingsTab
        ).select()

    def _dataset_manager(self):
        return ServiceRegistry.get(self.dataset_manager_type)

    def _main_window(self):
        dataset_manager = self._dataset_manager()
        if dataset_manager is None:
            return None
        return dataset_manager.service_adapter.main_window

    def _emit_main_window_global_config_changed(self, new_config) -> bool:
        dataset_manager = self._dataset_manager()
        if dataset_manager is None:
            return False

        dataset_manager.service_adapter.main_window.config_changed.emit(new_config)
        return True

    def _show_window(self, window: QWidget) -> None:
        window.show()
        window.raise_()
        window.activateWindow()


def register_arraypipe_window_handlers(
    window_authority: ArrayPipeWindowCreationAuthority | None = None,
    *,
    root_list_scope_pattern: str = rf"^{re.escape(DATASET_LIST_SCOPE_ID)}$",
) -> None:
    """Register ArrayPipe scope-to-window handlers with ScopeWindowRegistry."""
    authority = (
        ArrayPipeWindowCreationAuthority()
        if window_authority is None
        else window_authority
    )
    ScopeWindowRegistry.register_handler(
        pattern=StepEditorScope.handler_pattern(),
        handler=authority.create_step_editor_window,
        window_scope_resolver=StepEditorScope.window_scope_id_for_scope,
        field_path_resolver=StepEditorScope.window_field_path_for_scope,
    )

    ScopeWindowRegistry.register_handler(
        pattern=PipelineScopeIdentity.handler_pattern(),
        window_scope_resolver=pipeline_scope_window_id,
    )

    ScopeWindowRegistry.register_handler(
        pattern=ORCHESTRATOR_SCOPE_PATTERN,
        handler=authority.create_dataset_config_window,
    )

    ScopeWindowRegistry.register_handler(
        pattern=root_list_scope_pattern,
        handler=authority.create_dataset_root_window,
    )

    ScopeWindowRegistry.register_handler(
        pattern=r"^$",
        handler=authority.create_global_config_window,
        window_scope_resolver=global_config_window_scope_id,
    )
    ScopeWindowRegistry.register_handler(
        pattern=rf"^{authority.global_config_window_identity.require_value()}$",
        handler=authority.create_global_config_window,
        window_scope_resolver=global_config_window_scope_id,
    )

    ScopeWindowRegistry.register_handler(
        pattern=rf"^{re.escape(authority.ui_config_type.object_state_scope_id())}$",
        handler=authority.create_global_config_window,
        window_scope_resolver=global_config_window_scope_id,
    )

    logger.info(
        "[WINDOW_FACTORY] Registered window handlers via %s",
        type(authority).__name__,
    )
