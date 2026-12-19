"""Domainless Qt manager widget rendering an ArrayPipe Session's dataset list."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import ClassVar

from arraypipe.session.code_document import DatasetManagerOrchestratorCodePayload
from formbridge.bridge.contracts import UiOwnedStateSurfaceDeclaration
from formbridge.core.path_cache import PathCacheKey
from formbridge.managers.item_hooks import AttributeItemIdProjection, ManagerItemHooks
from formbridge.managers.selection_controller import ItemIdSelectionPayloadProjection
from formbridge.managers.state_binding import ManagerStateBinding
from formbridge.managers.workflows import ManagerCodeExecutionWorkflow
from formbridge.selection import SelectedItems, SelectionScope
from formbridge.services.window_code_document import use_external_code_editor
from objectstate import DataclassFieldAccess
from objectstate.object_state import ObjectState, ObjectStateRegistry
from pyqt_reactive.theming import ColorScheme
from pyqt_reactive.widgets.editors.simple_code_editor import SimpleCodeEditorService
from pyqt_reactive.widgets.mixins import restore_selection_by_id
from pyqt_reactive.widgets.shared.abstract_manager_widget import (
    AbstractManagerWidget,
    ListItemFormat,
)
from pyqt_reactive.widgets.shared.scope_visual_config import ListItemType
from pyqt_reactive.windows.config_window import (
    ConfigSaveParticipant,
    ConfigWindowTabSpec,
)
from PySide6.QtCore import Signal
from typing_extensions import override

from arraypipe.agent.dto.session import DatasetRootsRequest
from arraypipe.authoring.session.dataset_activity import (
    DatasetActivity,
    output_relations,
)
from arraypipe.authoring.session.operations.datasets import (
    AddDatasets,
    EditDatasetConfig,
    ShowDatasetCode,
    ShowDatasetImages,
    ShowLiveResults,
)
from arraypipe.authoring.session.views import DatasetListView
from arraypipe.authoring.ui_identities import (
    DatasetListStateSurfaceIdentity,
    DatasetListWidgetIdentity,
    DatasetLiveMeasurementsStateSurfaceIdentity,
)
from arraypipe.config.pipeline_config import PipelineConfig
from arraypipe.execution.session_events import (
    DatasetFailureEvent,
    DatasetsChanged,
    DatasetStateChanged,
    ErrorReported,
    GlobalConfigChanged,
    LiveMeasurementAvailable,
    LogsCleared,
    PipelineChanged,
    RuntimeProjectionChanged,
    SelectionChanged,
    StatusReported,
)
from arraypipe.qt.config import BaseUIConfig
from arraypipe.qt.session_rendering import (
    GuiRenderer,
    OperationPresenter,
    QtSessionEventRelay,
    RequestPrompter,
)
from arraypipe.qt.widgets.shared.manager_mixins import SingleRowActionManagerMixin
from arraypipe.qt.windows.config_window import ArrayPipeConfigWindow
from arraypipe.qt.windows.dataset_viewer_window import DatasetViewerWindow
from arraypipe.qt.windows.live_measurements_window import (
    ArrayPipeLiveMeasurementsWindow,
)
from arraypipe.session.dataset_document import (
    AllDatasetDocumentScope,
    DatasetDocument,
    DatasetDocumentScope,
    apply_dataset_document,
    render_dataset_document,
)
from arraypipe.session.datasets import DatasetRow
from arraypipe.session.session import Session

@dataclass(frozen=True, slots=True)
class DatasetManagerCodeWorkflow(ManagerCodeExecutionWorkflow):
    """Applies an edited dataset document to the session."""

    workflow_key = "dataset_manager"
    session: Session
    scope: DatasetDocumentScope = field(default_factory=AllDatasetDocumentScope)

    def migration_namespace(self, code: str, error: Exception) -> dict | None:
        del code, error
        return None

    def apply_namespace(self, namespace) -> bool:
        apply_dataset_document(
            self.session,
            DatasetManagerOrchestratorCodePayload.from_namespace(namespace),
            self.scope,
        )
        return True

    def validate_namespace(self, namespace) -> bool:
        DatasetManagerOrchestratorCodePayload.from_namespace(namespace)
        return True


logger = logging.getLogger(__name__)


class ArrayPipeDatasetManagerWidget(
    SingleRowActionManagerMixin,
    AbstractManagerWidget,
):
    """Manage datasets through initialization, compilation, and execution.

    Holds no session state: rows, selection, pending work, compiled artifacts,
    and execution state are read directly from ``Session``; buttons are driven
    by ``DatasetListView.operations``; updates arrive as session events.
    """

    SESSION_VIEW = DatasetListView
    TITLE = DatasetListWidgetIdentity.require_title()
    UI_STATE_SURFACE_DECLARATIONS: ClassVar[tuple[UiOwnedStateSurfaceDeclaration, ...]] = (
        UiOwnedStateSurfaceDeclaration(
            identity=DatasetListStateSurfaceIdentity,
            title="Dataset manager state",
            payload_schema="arraypipe.ui.dataset_manager_state.v1",
            related_action_ids=tuple(
                operation.operation_id for operation in DatasetListView.operations
            ),
        ),
        UiOwnedStateSurfaceDeclaration(
            identity=DatasetLiveMeasurementsStateSurfaceIdentity,
            title="Live measurement results",
            payload_schema="arraypipe.ui.live_measurements_state.v1",
            related_action_ids=(ShowLiveResults.operation_id,),
        ),
    )
    UI_BRIDGE_WIDGET_IDENTITY = DatasetListWidgetIdentity
    live_measurements_window_class: ClassVar[type[ArrayPipeLiveMeasurementsWindow]] = (
        ArrayPipeLiveMeasurementsWindow
    )
    dataset_viewer_window_class: ClassVar[type[DatasetViewerWindow]] = (
        DatasetViewerWindow
    )
    HELP_KNOWLEDGE_TARGET: ClassVar[object | None] = None
    HELP_BUTTON_OBJECT_NAME: ClassVar[str] = "dataset_manager_help_button"
    ITEM_NAME_SINGULAR = "dataset"
    ITEM_NAME_PLURAL = "datasets"
    SELECTION_PAYLOAD_PROJECTION = ItemIdSelectionPayloadProjection()
    SELECTION_CLEARED_PAYLOAD = ""
    SCOPE_ITEM_TYPE = ListItemType.ORCHESTRATOR
    STATE_BINDING = ManagerStateBinding(
        items_attr="datasets",
        selection_attr="selected_dataset_path",
        selection_signal_attr="list_selection_changed",
    )
    ITEM_HOOKS = ManagerItemHooks(
        id_projection=AttributeItemIdProjection("scope.scope_id"),
        preserve_selection_pred=lambda self: bool(self.datasets),
    )
    LIST_ITEM_FORMAT = ListItemFormat(
        first_line=(),
        preview_line=("num_workers",),
        detail_line_field="path",
    )

    list_selection_changed = Signal(str)
    dataset_selected = Signal(str)
    runtime_progress_projection_changed = Signal(object)
    clear_subprocess_logs = Signal()

    def __init__(
        self,
        service_adapter,
        session: Session,
        color_scheme: ColorScheme | None = None,
        gui_config: BaseUIConfig | None = None,
        parent=None,
    ) -> None:
        if gui_config is None:
            raise TypeError(f"{type(self).__name__} requires a resolved UI config")
        self._ui_config = gui_config
        self.session = session
        self.live_measurements_window: ArrayPipeLiveMeasurementsWindow | None = None
        super().__init__(service_adapter, color_scheme, parent=parent)
        self.code_execution_workflow = DatasetManagerCodeWorkflow(session)
        self._events = QtSessionEventRelay(session, parent=self)
        self._events.published.connect(self._on_session_record)
        self.setup_ui()
        self.setup_manager_connections()
        self.update_button_states()

    # -- configuration --------------------------------------------------------

    def set_ui_config(self, config: BaseUIConfig) -> None:
        self._ui_config = config
        self.session.set_transport_config(config.zmq)
        self.session.set_progress_interval(config.progress.update_interval_ms / 1000)

    def setup_ui(self) -> None:
        super().setup_ui()
        if self.HELP_KNOWLEDGE_TARGET is not None:
            self.context_help_button = self.install_context_help_button(
                title_layout=self.manager_header.title_layout,
                object_name=self.HELP_BUTTON_OBJECT_NAME,
            )

    def cleanup(self) -> None:
        self._events.close()
        self._time_travel_binding.disconnect()
        self._list_visual_state.dispose()

    # -- session state, read through -----------------------------------------

    @property
    def datasets(self) -> list[DatasetRow]:
        return self.session.dataset_rows()

    @property
    def selected_dataset_path(self) -> str:
        return self.session.current_scope_id

    @selected_dataset_path.setter
    def selected_dataset_path(self, scope_id: str) -> None:
        selected = self.selection_scope_ids()
        self.session.select(selected or ((scope_id,) if scope_id else ()))

    def selection_scope_ids(self) -> tuple[str, ...]:
        return tuple(row.scope.scope_id for row in self.get_selected_items())

    # -- session events -------------------------------------------------------

    def on_datasets_changed(self, event: DatasetsChanged) -> None:
        del event
        self.update_item_list()

    def on_dataset_state_changed(self, event: DatasetStateChanged) -> None:
        del event
        self.update_item_list()

    def on_pipeline_changed(self, event: PipelineChanged) -> None:
        del event
        self.update_item_list()

    def on_status_reported(self, event: StatusReported) -> None:
        self.status_message.emit(event.text)

    def on_error_reported(self, event: ErrorReported) -> None:
        self.service_adapter.show_error_dialog(event.text)

    def on_dataset_failure(self, event: DatasetFailureEvent) -> None:
        self.service_adapter.show_error_dialog(event.message)

    def on_selection_changed(self, event: SelectionChanged) -> None:
        self._post_update_list()
        self.dataset_selected.emit(event.current_scope_id)

    def on_runtime_projection_changed(self, event: RuntimeProjectionChanged) -> None:
        self.runtime_progress_projection_changed.emit(event.projection)

    def on_live_measurement_available(self, event: LiveMeasurementAvailable) -> None:
        if self.live_measurements_window is not None:
            self.live_measurements_window.set_orchestrator(
                self.results_orchestrator(event.notification.event.subject_id)
            )
            self.live_measurements_window.refresh(select_latest=True)

    def on_logs_cleared(self, event: LogsCleared) -> None:
        del event
        self.clear_subprocess_logs.emit()
        if self.live_measurements_window is not None:
            self.live_measurements_window.refresh()

    def on_global_config_changed(self, event: GlobalConfigChanged) -> None:
        self.service_adapter.set_global_config(event.config)

    # -- list rendering -------------------------------------------------------

    def on_time_travel_complete(self, dirty_states, triggering_scope) -> None:
        del dirty_states, triggering_scope
        self.update_item_list()
        self.update_button_states()

    def format_item_for_display(
        self,
        item: DatasetRow,
        live_ctx=None,
    ) -> tuple[str, str]:
        del live_ctx
        return (self._format_item_content(item, 0, None), item.scope.scope_id)

    @override
    def _format_item_content(self, item: DatasetRow, index: int, context: None):
        del index, context
        return self.build_item_display_from_format(
            item=item,
            item_name=item.scope.display_name,
            status_prefix=DatasetActivity(self.session, item.scope.scope_id).status_prefix,
            detail_line=item.scope.scope_id,
        )

    @override
    def _get_list_item_tooltip(self, item: DatasetRow) -> str:
        orchestrator = ObjectStateRegistry.get_object(item.scope.scope_id)
        return f"Status: {orchestrator.state.name}" if orchestrator else ""

    @override
    def _get_item_scope_id(self, item: DatasetRow, index: int) -> str | None:
        del index
        return item.scope.scope_id

    @override
    def _get_scope_for_item(self, item: DatasetRow) -> str:
        return item.scope.scope_id

    @override
    def _post_update_list(self) -> None:
        if not self.datasets:
            return
        if self.selected_dataset_path:
            restore_selection_by_id(self.item_list, self.selected_dataset_path)
            return
        self.item_list.setCurrentRow(0)

    @override
    def _handle_items_reordered(self, from_index: int, to_index: int) -> None:
        self.session.reorder_dataset(from_index, to_index)

    def _get_current_orchestrator(self):
        if not self.selected_dataset_path:
            return None
        return ObjectStateRegistry.get_object(self.selected_dataset_path)

    def action_add(self) -> None:
        self.handle_button_action(AddDatasets.operation_id)

    @override
    def show_item_editor(self, item: DatasetRow) -> None:
        del item
        self.handle_button_action(EditDatasetConfig.operation_id)

    # -- code document --------------------------------------------------------

    def dataset_document(
        self,
        selection_mode: type[SelectionScope] = SelectedItems,
        *,
        clean_mode: bool = True,
    ) -> DatasetDocument:
        """The dataset code document: the selection, else every dataset."""
        every = tuple(row.scope.scope_id for row in self.datasets)
        scope_ids = selection_mode.pick(self.selection_scope_ids(), every) or every
        return render_dataset_document(
            self.session, scope_ids, selection_mode=selection_mode,
            clean_mode=clean_mode,
        )

    def code_document_operations(self, scope: DatasetDocumentScope):
        """Manager operations whose code application is bounded by ``scope``."""
        return replace(
            self._action_operations(),
            apply_code_namespace=DatasetManagerCodeWorkflow(
                self.session, scope
            ).apply_namespace,
        )

    def show_dataset_code(self, selection_mode: type[SelectionScope]) -> None:
        """Open the dataset code document in the code editor."""
        document = self.dataset_document(selection_mode)
        operations = self.code_document_operations(
            DatasetDocumentScope.from_carrier(document)
        )
        SimpleCodeEditorService(self).edit_code(
            initial_content=document.source,
            title="Edit Orchestrator Configuration",
            callback=lambda edited: self._action_controller.apply_edited_code(
                operations, edited
            ),
            use_external=use_external_code_editor(),
            declaration_type=type(document.payload),
            code_data={"clean_mode": document.clean_mode},
        )

    def selected_results_orchestrator(self):
        """The orchestrator whose results the currently selected dataset shows."""
        selected = self.selection_scope_ids()
        if not selected:
            return None
        return self.results_orchestrator(selected[0])

    def results_orchestrator(self, scope_id: str):
        """The orchestrator whose results a dataset's live measurements show."""
        relation = output_relations(
            tuple(self.datasets), self.session.global_config.path_planning_config
        ).get(scope_id)
        if relation is not None:
            source_obj = relation.resolve_source_scope(ObjectStateRegistry)
            if source_obj is not None:
                return source_obj
        orchestrator = ObjectStateRegistry.get_object(scope_id)
        return (
            None
            if orchestrator is None
            else orchestrator.state.initialized_orchestrator(orchestrator)
        )

    def show_live_results_window(self) -> None:
        """Open or refresh the live measurements window for the active orchestrator."""
        orchestrator = self.selected_results_orchestrator()
        if self.live_measurements_window is None:
            self.live_measurements_window = self.live_measurements_window_class(
                self.session.live_measurements,
                orchestrator=orchestrator,
                color_scheme=self.color_scheme,
                zmq_config=self._ui_config.zmq,
                progress_config=self._ui_config.progress,
                parent=self,
            )
        else:
            self.live_measurements_window.set_orchestrator(orchestrator)
        window = self.live_measurements_window
        window.refresh(select_latest=True)
        window.show()
        window.raise_()
        window.activateWindow()


class DatasetImport(PathCacheKey):
    """The directory a dataset was last added from."""


class AddDatasetsPrompter(RequestPrompter):
    operation = AddDatasets

    def prompt(self, renderer: GuiRenderer) -> DatasetRootsRequest | None:
        manager = renderer.main_window.dataset_manager_widget
        selected = manager.service_adapter.show_cached_directory_dialog(
            cache_key=DatasetImport,
            title="Select Dataset Directory",
            fallback_path=Path.home(),
            allow_multiple=True,
        )
        if not selected:
            manager.status_message.emit("Dataset selection cancelled")
            return None
        return DatasetRootsRequest(roots=tuple(str(path) for path in selected))


class EditDatasetConfigPresenter(OperationPresenter):
    operation = EditDatasetConfig

    def present(self, renderer: GuiRenderer, request) -> None:
        manager = renderer.main_window.dataset_manager_widget
        session = manager.session
        states = [
            ObjectStateRegistry.get_by_scope(scope_id) for scope_id in request.scope_ids
        ]
        representative = states[0]
        if not isinstance(representative.saved_object, PipelineConfig):
            raise TypeError("Dataset ObjectState does not delegate to PipelineConfig.")

        def save(new_config: PipelineConfig) -> None:
            for config_field in fields(new_config):
                logger.debug(
                    "CONFIG SAVE %s = %s",
                    config_field.name,
                    DataclassFieldAccess.raw_value(new_config, config_field.name),
                )
            session.apply_dataset_configs(
                {scope_id: new_config for scope_id in request.scope_ids}
            )

        open_config_window(manager, representative, save, tuple(request.scope_ids))


def open_config_window(
    manager: ArrayPipeDatasetManagerWidget,
    state: ObjectState,
    on_save,
    mutation_scope_ids: tuple[str, ...],
) -> None:
    def require_mutation_allowed() -> None:
        for scope_id in mutation_scope_ids:
            manager.session.require_definition_mutation_allowed(scope_id)

    window = ArrayPipeConfigWindow(
        tabs=(
            ConfigWindowTabSpec(
                state=state,
                save_participant=ConfigSaveParticipant(apply=on_save, rollback=on_save),
                before_mutation=require_mutation_allowed,
            ),
        ),
        color_scheme=manager.color_scheme,
        parent=manager,
        scope_id=state.scope_id,
    )
    window.show()
    window.raise_()
    window.activateWindow()


class ShowDatasetCodePresenter(OperationPresenter):
    operation = ShowDatasetCode

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        renderer.main_window.dataset_manager_widget.show_dataset_code(SelectedItems)


class ShowLiveResultsPresenter(OperationPresenter):
    operation = ShowLiveResults

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        renderer.main_window.dataset_manager_widget.show_live_results_window()


class ShowDatasetImagesPresenter(OperationPresenter):
    operation = ShowDatasetImages

    def present(self, renderer: GuiRenderer, request) -> None:
        manager = renderer.main_window.dataset_manager_widget
        for scope_id in request.scope_ids:
            manager.dataset_viewer_window_class(
                orchestrator=ObjectStateRegistry.get_object(scope_id),
                zmq_config=manager._ui_config.zmq,
                progress_config=manager._ui_config.progress,
                parent=manager,
            ).show()
