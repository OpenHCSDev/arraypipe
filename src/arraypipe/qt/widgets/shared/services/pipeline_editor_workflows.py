"""Workflow services owned by the pipeline editor widget."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.function_pattern_normalization import normalize_function_pattern
from arraypipe.array_callable.function_pattern_syntax import FunctionNameGroupKeyMixin
from arraypipe.debug.debug_runtime import DebugCommandType, RunDebugCommand
from arraypipe.debug.debug_types import DebugCursor
from arraypipe.debug.debug_view_models import DebugViewModel
from arraypipe.io.pipeline_document import PipelineDocumentCodec
from arraypipe.steps.abstract import AbstractStep
from objectstate.object_state import ObjectState
from PySide6.QtWidgets import QFileDialog
from formbridge.managers.workflows import ManagerCodeExecutionWorkflow

from arraypipe.debug.pipeline_debug_actions import (
    DebugActionWorkflow,
    PipelineDebugActionDeclarationBase,
)
from collections.abc import Callable
from enum import Enum
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.config.streaming_config_declarations import ViewerFamily
from arraypipe.debug.debug_artifacts import (
    DebugArtifactRef,
    DebugSnapshot,
    DebugSnapshotStore,
)
from arraypipe.debug.debug_snapshot_stores import LocalDebugSnapshotStore
from arraypipe.debug.debug_view_models import (
    DebugViewSection,
    DebugViewSectionDeclarationBase,
    DebugViewSectionRenderer,
    DebugViewTable,
    TableDebugViewSection,
    TextDebugViewSection,
)
from arraypipe.debug.debug_views import snapshot_view_model
from pyqt_reactive.widgets.shared import ActionTabbedWindowBody, ActionTabSpec


@dataclass(frozen=True, slots=True)
class DebugArtifactOpenRequest:
    """Typed request to open one debug artifact in a registered viewer."""

    artifact_ref: DebugArtifactRef
    viewer_type: Enum


@dataclass(frozen=True, slots=True)
class DebugArtifactMaterializeRequest:
    """Typed request to export one debug artifact through the host GUI."""

    artifact_ref: DebugArtifactRef


class _QtDebugSectionWidgetRenderer(DebugViewSectionRenderer[QWidget]):
    """Build the Qt body widget for one polymorphic debug view section."""

    def __init__(self, window: DebugInspectorWindow) -> None:
        self._window = window

    def render_table_section(self, section: TableDebugViewSection) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        section_declaration = DebugViewSectionDeclarationBase.__registry__[section.kind]
        if not section.table.rows:
            layout.addWidget(
                QLabel(
                    section.table.empty_message
                    or section_declaration.empty_message()
                )
            )
        layout.addWidget(self._window._table_widget(section.table))
        return widget

    def render_text_section(self, section: TextDebugViewSection) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(section.text)
        layout.addWidget(text)
        return widget


@dataclass(frozen=True, slots=True)
class DebugArtifactActionsModel:
    """Viewer-action projection for one debug snapshot."""

    artifact_refs: tuple[DebugArtifactRef, ...]
    viewer_types: tuple[Enum, ...]

    @classmethod
    def from_snapshot(cls, snapshot: DebugSnapshot) -> DebugArtifactActionsModel:
        return cls(
            artifact_refs=(
                snapshot.output_artifact_refs
                + snapshot.preview_refs
                + snapshot.input_artifact_refs
            ),
            viewer_types=StreamingConfig.supported_viewer_types(),
        )

    @property
    def has_actions(self) -> bool:
        return bool(self.artifact_refs and self.viewer_types)


class DebugInspectorWindow(QDialog):
    """Window that renders a renderer-independent debug view model."""

    artifact_open_requested = Signal(object)
    artifact_export_requested = Signal(object)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        snapshot_renderer: Callable[[DebugSnapshot], DebugViewModel] | None = None,
    ) -> None:
        super().__init__(parent)
        self.snapshot_renderer = (
            snapshot_view_model
            if snapshot_renderer is None
            else snapshot_renderer
        )
        self.current_snapshot: DebugSnapshot | None = None
        self.setWindowTitle("Debug Inspector")
        self.setModal(False)
        self.resize(900, 650)

        self._layout = QVBoxLayout(self)
        self.title_label = QLabel("No debug snapshot selected")
        self.title_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._layout.addWidget(self.title_label)

        self.tab_body = ActionTabbedWindowBody(parent=self)
        self._layout.addWidget(self.tab_body, 1)

    def set_snapshot(self, snapshot: DebugSnapshot) -> None:
        self.current_snapshot = snapshot
        self.set_view_model(self.snapshot_renderer(snapshot))

    def set_inspection_view_model(self, view_model: DebugViewModel) -> None:
        """Render a non-snapshot debug inspection view."""

        self.current_snapshot = None
        self.set_view_model(view_model)

    def load_snapshot(
        self,
        *,
        root_path: str | Path,
        debug_session_id: str,
        snapshot_id: str,
    ) -> DebugSnapshot:
        """Load and render one snapshot from the local debug snapshot store."""

        snapshot = LocalDebugSnapshotStore(
            root_path=Path(root_path),
            debug_session_id=debug_session_id,
        ).read_snapshot(snapshot_id)
        self.set_snapshot(snapshot)
        return snapshot

    def load_snapshot_from_store(
        self,
        *,
        store: DebugSnapshotStore,
        snapshot_id: str,
    ) -> DebugSnapshot:
        """Load and render one snapshot from any debug snapshot store."""

        snapshot = store.read_snapshot(snapshot_id)
        self.set_snapshot(snapshot)
        return snapshot

    def set_view_model(self, view_model: DebugViewModel) -> None:
        self.title_label.setText(view_model.title)
        self._replace_tab_body()
        for section in view_model.sections:
            self.tab_body.add_tab(
                ActionTabSpec(
                    label=section.title,
                    content=self._section_widget(section),
                    actions=self._section_actions_widget(section),
                )
            )

    def _replace_tab_body(self) -> None:
        self._layout.removeWidget(self.tab_body)
        self.tab_body.deleteLater()
        self.tab_body = ActionTabbedWindowBody(parent=self)
        self._layout.addWidget(self.tab_body, 1)

    def _section_widget(self, section: DebugViewSection) -> QWidget:
        return section.accept_renderer(_QtDebugSectionWidgetRenderer(self))

    def _section_actions_widget(self, section: DebugViewSection) -> QWidget | None:
        if self.current_snapshot is None or not section.supports_artifact_actions():
            return None
        return self._artifact_actions_widget(self.current_snapshot)

    @staticmethod
    def _table_widget(table: DebugViewTable) -> QTableWidget:
        widget = QTableWidget(len(table.rows), len(table.columns))
        widget.setHorizontalHeaderLabels(table.columns)
        for row_index, row in enumerate(table.rows):
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                widget.setItem(row_index, column_index, item)
        widget.resizeColumnsToContents()
        widget.resizeRowsToContents()
        return widget

    def _artifact_actions_widget(self, snapshot: DebugSnapshot) -> QGroupBox | None:
        actions_model = DebugArtifactActionsModel.from_snapshot(snapshot)
        if not actions_model.has_actions:
            return None
        group = QGroupBox("Open Artifacts")
        layout = QVBoxLayout(group)
        for artifact_ref in actions_model.artifact_refs:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{artifact_ref.kind.value}: {artifact_ref.name}"))
            export_button = QPushButton("Export")
            export_button.clicked.connect(
                lambda _=False, ref=artifact_ref: self.request_export_artifact(ref)
            )
            row.addWidget(export_button)
            for viewer_type in actions_model.viewer_types:
                button = QPushButton(ViewerFamily.named(viewer_type).display_name)
                button.clicked.connect(
                    lambda _=False, ref=artifact_ref, target=viewer_type: (
                        self.request_open_artifact(ref, target)
                    )
                )
                row.addWidget(button)
            row.addStretch(1)
            layout.addLayout(row)
        return group

    def request_open_artifact(
        self,
        artifact_ref: DebugArtifactRef,
        viewer_type: Enum,
    ) -> None:
        """Emit a typed request for the host GUI to stream a debug artifact."""

        self.artifact_open_requested.emit(
            DebugArtifactOpenRequest(
                artifact_ref=artifact_ref,
                viewer_type=viewer_type,
            )
        )

    def request_export_artifact(self, artifact_ref: DebugArtifactRef) -> None:
        """Emit a typed request for the host GUI to materialize a debug artifact."""

        self.artifact_export_requested.emit(
            DebugArtifactMaterializeRequest(artifact_ref=artifact_ref)
        )


def is_debug_inspector_export(name: str, value: object) -> bool:
    return (
        isinstance(value, type)
        and value.__module__ == __name__
        and not name.startswith("_")
    )


__all__ = tuple(
    name for name, value in globals().items() if is_debug_inspector_export(name, value)
)


logger = logging.getLogger(__name__)

TimeTravelDirtyStates: TypeAlias = Iterable[tuple[str, ObjectState]]


@dataclass(frozen=True, slots=True, kw_only=True)
class FunctionPatternInvocationBadge(FunctionNameGroupKeyMixin):
    """GUI badge for one invocation in a FunctionStep function pattern."""

    is_current_cursor: bool = False
    is_dirty_replay_start: bool = False

    @property
    def text(self) -> str:
        prefix = "▶ " if self.is_current_cursor else ""
        suffix = " *" if self.is_dirty_replay_start else ""
        return f"{prefix}{self.group_key}[{self.position}] {self.function_name}{suffix}"

    @property
    def is_visible(self) -> bool:
        """Only debug-significant invocations need a title badge."""
        return self.is_current_cursor or self.is_dirty_replay_start


@dataclass(frozen=True, slots=True)
class PipelineEditorFunctionPresentation:
    """Owns function-pattern names, preview text, and invocation badges."""

    editor: Any

    def _function_pattern_badges(
        self,
        func: Any,
        *,
        step_index: int | None = None,
    ) -> tuple[FunctionPatternInvocationBadge, ...]:
        if not func:
            return ()
        normalized = normalize_function_pattern(func)
        editor = self.editor
        displayed = (
            editor.session.displayed_debug_session(editor.current_dataset)
            if editor.current_dataset
            else None
        )
        cursor = None if displayed is None else displayed.cursor
        dirty_cursor = None if displayed is None else displayed.dirty_from_cursor
        return tuple(
            FunctionPatternInvocationBadge(
                group_key=item.key.group_key,
                position=item.key.position,
                function_name=item.key.function_name,
                is_current_cursor=(
                    self._cursor_matches_step_index(cursor, step_index)
                    and cursor.matches_invocation_key_parts(
                        group_key=item.key.group_key,
                        position=item.key.position,
                        function_name=item.key.function_name,
                    )
                    if cursor is not None
                    else False
                ),
                is_dirty_replay_start=(
                    self._cursor_matches_step_index(dirty_cursor, step_index)
                    and dirty_cursor.matches_invocation_key_parts(
                        group_key=item.key.group_key,
                        position=item.key.position,
                        function_name=item.key.function_name,
                    )
                    if dirty_cursor is not None
                    else False
                ),
            )
            for item in normalized.iter_items()
        )

    def format_func_preview(
        self,
        func,
        state=None,
        *,
        step_index: int | None = None,
    ) -> str | None:
        badges = tuple(
            badge
            for badge in self._function_pattern_badges(func, step_index=step_index)
            if badge.is_visible
        )
        if badges:
            return "func=" + " | ".join(badge.text for badge in badges)
        if isinstance(func, tuple) and len(func) >= 1:
            return f"func={self.func_name(func)}"
        if isinstance(func, list) and func:
            func_names = [self.func_name(f) for f in func if f is not None]
            return f"func=[{', '.join(func_names)}]"
        if callable(func):
            func_name = CallableContract.from_callable(func).function_name
            return f"func={func_name}"
        if isinstance(func, dict):
            orchestrator = self.editor._get_current_orchestrator()
            metadata_cache = orchestrator.metadata_cache if orchestrator else None
            step = (
                AbstractStep.coerce_optional(state.to_object(update_delegate=False))
                if state
                else None
            )
            grouping_axes = (
                step.processing_config.grouping_axes()
                if step is not None
                else ()
            )
            entries = []
            for key in sorted(func.keys()):
                display_name = None
                if grouping_axes and metadata_cache:
                    display_name = metadata_cache.get_component_metadata(
                        grouping_axes[0], str(key)
                    )
                if display_name is None:
                    display_name = str(key)
                entries.append(f"{display_name}: {self.func_name(func[key])}")
            return f"func={{{', '.join(entries)}}}"
        return None

    def badge_provider(
        self,
        step: AbstractStep,
        *,
        step_index: int,
    ) -> Callable[[str, int, Callable], str | None]:
        badges = {
            (badge.group_key, badge.position, badge.function_name): badge
            for badge in self._function_pattern_badges(
                step.func,
                step_index=step_index,
            )
        }

        def badge_text(group_key: str, position: int, func: Callable) -> str | None:
            badge = badges.get((group_key, position, self.func_name(func)))
            return badge.text if badge is not None and badge.is_visible else None

        return badge_text

    @staticmethod
    def _cursor_matches_step_index(cursor: DebugCursor, step_index: int | None) -> bool:
        return False if step_index is None else cursor.step_index == step_index

    def func_name(self, func_entry) -> str:
        if isinstance(func_entry, tuple) and len(func_entry) >= 1:
            return CallableContract.from_callable(func_entry[0]).function_name
        if isinstance(func_entry, list) and func_entry:
            first = self.func_name(func_entry[0])
            if len(func_entry) > 1:
                last = self.func_name(func_entry[-1])
                return f"{first}→{last}"
            return first
        if callable(func_entry):
            return CallableContract.from_callable(func_entry).function_name
        return str(func_entry)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class PipelineEditorDebugWorkflow(DebugActionWorkflow):
    """Owns debug-toolbar command dispatch and snapshot inspector routing."""

    editor: Any

    def handle_command(self, command) -> None:
        declaration = PipelineDebugActionDeclarationBase.for_command_type(
            command.command_type
        )
        declaration.invoke(self)

    def show_status(self, message: str) -> None:
        """Present one declaration-owned debug status message."""

        self.editor.status_message.emit(message)

    def run_command(
        self,
        command_type: type[DebugCommandType] = RunDebugCommand,
    ) -> None:
        scope_id = self.editor.current_dataset
        if not scope_id:
            self.editor.status_message.emit("Select a dataset before running debug mode.")
            return
        session = self.editor.session
        command_label = command_type.name.replace("_", " ")
        self.editor.status_message.emit(f"Submitting debug {command_label} for {scope_id}")
        cursor = self._replay_cursor(command_type)
        session.debug_terminal_summaries.pop(scope_id, None)
        session.start(
            session.run_debug,
            scope_id,
            command_type=command_type,
            pause_step_indices=self.pause_step_indices(),
            start_step_index=0 if cursor is None else cursor.step_index,
            start_after_invocation_key=None if cursor is None else cursor.invocation_key,
        )

    def pause_step_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, step in enumerate(self.editor.displayed_steps)
            if step.debug_pause
        )

    def _replay_cursor(self, command_type: type[DebugCommandType]) -> DebugCursor | None:
        scope_id = self.editor.current_dataset
        displayed = self.editor.session.displayed_debug_session(scope_id)
        return command_type.handle_replay_cursor(displayed, scope_id, self)

    def stop_command(self) -> None:
        self.editor.session.stop_execution(True)
        self.editor.status_message.emit("Requested debug execution stop.")

    def show_runtime_inspection(self) -> None:
        active = self.editor.debug_session_context().active_session
        if active is None:
            self.editor.status_message.emit(
                "Runtime inspection requires an active debug session."
            )
            return
        session = self.editor.session

        async def inspect() -> None:
            view_model = await session.inspect_debug_runtime(
                debug_session_id=active.debug_session_id,
            )
            session.main_thread.post(lambda: self._render_runtime_inspection(view_model))

        session.start(inspect)

    def _inspector(self) -> DebugInspectorWindow:
        if self.editor.debug_inspector_window is None:
            self.editor.debug_inspector_window = DebugInspectorWindow(self.editor)
            self.editor.debug_inspector_window.artifact_export_requested.connect(
                self.handle_artifact_export_request
            )
            self.editor.debug_inspector_window.artifact_open_requested.connect(
                self.handle_artifact_open_request
            )
        return self.editor.debug_inspector_window

    def _render_runtime_inspection(self, view_model: DebugViewModel) -> None:
        inspector = self._inspector()
        inspector.set_inspection_view_model(view_model)
        inspector.show()
        inspector.raise_()

    def show_snapshot(self, notification) -> None:
        context = notification.debug_context
        if not context.has_snapshot_location():
            self.editor.status_message.emit(
                "Debug snapshot event did not include a snapshot store."
            )
            return
        inspector = self._inspector()
        snapshot = notification.snapshot
        if snapshot is not None:
            inspector.set_snapshot(snapshot)
        else:
            snapshot = context.load_snapshot_for_inspector(
                inspector,
                self.editor.service_adapter,
            )
        self.editor.session.inspect_debug_snapshot(notification, snapshot)
        inspector.show()
        inspector.raise_()
        self.editor.status_message.emit(
            f"Loaded debug snapshot {context.snapshot_id} for "
            f"{notification.progress_event.step_name}"
        )

    def handle_artifact_open_request(self, request) -> None:
        self.editor.status_message.emit(
            "Debug artifact viewer request queued for "
            f"{request.viewer_type.family.display_name}: {request.artifact_ref.name}"
        )

    def handle_artifact_export_request(self, request) -> None:
        scope_id = self.editor.current_dataset
        session = self.editor.session
        displayed = session.displayed_debug_session(scope_id) if scope_id else None
        if displayed is None:
            self.editor.status_message.emit(
                "Debug artifact export requires an active debug session."
            )
            return
        export_root = QFileDialog.getExistingDirectory(
            self.editor,
            "Export Debug Artifact",
            str(Path.home()),
        )
        if not export_root:
            return
        session.start(
            session.export_debug_artifact,
            debug_session_id=displayed.debug_session_id,
            artifact_ref=request.artifact_ref,
            export_root=export_root,
            snapshot_store_ref=displayed.snapshot_store_ref,
            snapshot_store_backend=displayed.snapshot_store_backend,
        )


@dataclass(frozen=True, slots=True)
class PipelineEditorCodeWorkflow(ManagerCodeExecutionWorkflow):
    """Applies an edited pipeline document to the current dataset."""

    workflow_key = "pipeline_editor"
    editor: Any

    def migration_namespace(self, code: str, error: Exception) -> dict | None:
        del code, error
        return None

    def apply_namespace(self, namespace: dict) -> bool:
        scope_id = self.editor.current_dataset
        if not scope_id:
            raise RuntimeError("Select a dataset before applying a pipeline document.")
        self.editor.session.set_pipeline_document(
            scope_id, PipelineDocumentCodec.from_namespace(namespace)
        )
        return True

    def validate_namespace(self, namespace: dict) -> bool:
        try:
            PipelineDocumentCodec.from_namespace(namespace)
        except (TypeError, ValueError):
            return False
        return True
