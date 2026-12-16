"""The step editor's tabs. Each is one ``StepEditorTab`` declaration, in tab order."""

from __future__ import annotations

from enum import Enum
from functools import cache
from typing import Self

from formbridge.services.tab_identity import TabLabelDeclarationMixin
from objectstate.context_manager import config_context
from objectstate.object_state import ObjectStateRegistry
from pyqt_reactive.widgets.function_list_editor import FunctionListEditorWidget
from pyqt_reactive.widgets.shared import ActionTabMaterialization
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from python_introspect import SignatureAnalyzer

from arraypipe.execution.session_events import (
    CompiledStateChanged,
    DatasetConfigChanged,
    DebugSnapshotAvailable,
    RuntimeArtifactAvailable,
)
from arraypipe.qt.widgets.step_parameter_editor import StepParameterEditorWidget
from arraypipe.qt.windows.dual_editor_session import StepEditorTab
from arraypipe.steps.abstract import AbstractStep
from arraypipe.array_steps.function_step import FunctionSpec, FunctionStep
from dataclasses import dataclass, replace
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactAddress
from arraypipe.artifact_store.runtime_stores import RuntimeValueStore
from arraypipe.artifacts.plans import ArtifactPlan
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.debug.debug_artifacts import DebugArtifactRef, DebugSnapshot
from arraypipe.session.progress_notifications import (
    RuntimeArtifactAvailableNotification,
)
from arraypipe.array_pipeline.artifact_inspection import (
    CompiledArtifactInspection,
    CompiledArtifactStepInspection,
)


@dataclass(frozen=True, slots=True)
class ArtifactPlanViewRow:
    """One exact compiled contract occurrence with optional runtime enrichment."""

    context_id: str
    axis_id: str
    callable_name: str
    spec: ArtifactSpec | None
    plan: ArtifactPlan | None
    runtime_location: str = ""
    value_type: str = ""

    @classmethod
    def for_step(
        cls,
        step: CompiledArtifactStepInspection,
        *,
        callable_name: str,
        spec: ArtifactSpec | None,
        plan: ArtifactPlan | None,
    ) -> ArtifactPlanViewRow:
        return cls(
            context_id=step.context_id,
            axis_id=step.axis_id,
            callable_name=callable_name,
            spec=spec,
            plan=plan,
        )

    @property
    def direction(self) -> str:
        if self.spec is not None:
            return self.spec.require_plan_type().plan_role
        if self.plan is None:
            raise RuntimeError("ArtifactPlanViewRow has neither contract nor plan.")
        return type(self.plan).plan_role

    @property
    def artifact_type_name(self) -> str:
        if self.spec is not None:
            return self.spec.artifact_type.value
        if self.plan is None:
            raise RuntimeError("ArtifactPlanViewRow has neither contract nor plan.")
        return self.plan.artifact_type.value

    @property
    def artifact_name(self) -> str:
        if self.spec is not None:
            return self.spec.name
        if self.plan is None:
            raise RuntimeError("ArtifactPlanViewRow has neither contract nor plan.")
        return self.plan.name

    @property
    def required_text(self) -> str:
        return "" if self.spec is None else ("yes" if self.spec.required else "no")

    @property
    def group_scope_text(self) -> str:
        if self.plan is None:
            return ""
        scope = self.plan.group_scope
        component = scope.for_scope_group_scope_text()
        keys = ", ".join("default" if key is None else key for key in scope.keys)
        return keys if not component else f"{component}: {keys}"

    @property
    def planned_path(self) -> str:
        return "" if self.plan is None else self.plan.path

    def with_runtime_address(
        self, address: RuntimeArtifactAddress
    ) -> ArtifactPlanViewRow:
        return replace(
            self,
            runtime_location=f"{address.location.backend}:{address.location.path}",
            value_type=address.for_address_with_runtime_address(),
        )

    def with_debug_ref(self, ref: DebugArtifactRef) -> ArtifactPlanViewRow:
        return replace(
            self,
            runtime_location=ref.format_runtime_location(),
            value_type=ref.format_value_type_summary(),
        )

    def for_row_with_runtime_notification(self, address):
        """Handle row presence for ArtifactPlanViewModel.with_runtime_notification."""
        return self.with_runtime_address(address) if self.plan is not None and RuntimeValueStore.address_matches_plan(address, self.plan, axis_id=self.axis_id) else self

    def for_row_with_debug_snapshot(self, ref, snapshot: DebugSnapshot):
        """Handle row presence for ArtifactPlanViewModel.with_debug_snapshot."""
        return ref.for_ref_with_debug_snapshot(self) if self.plan is not None and self.axis_id == snapshot.axis_id else self


@dataclass(frozen=True, slots=True)
class ArtifactPlanViewModel:
    """Renderer-independent view derived only from compiled plans and runtime facts."""

    subject_id: str | None = None
    step_index: int | None = None
    rows: tuple[ArtifactPlanViewRow, ...] = ()

    @classmethod
    def from_inspection(
        cls,
        inspection: CompiledArtifactInspection,
        *,
        step_index: int,
    ) -> ArtifactPlanViewModel:
        return cls(
            subject_id=inspection.subject_id,
            step_index=step_index,
            rows=tuple(
                row
                for step in inspection.steps_for_index(step_index)
                for row in cls._rows_for_step(step)
            ),
        )

    @staticmethod
    def _rows_for_step(
        step: CompiledArtifactStepInspection,
    ) -> tuple[ArtifactPlanViewRow, ...]:
        rows: list[ArtifactPlanViewRow] = []
        claimed_plans: list[ArtifactPlan] = []
        for invocation in step.invocations:
            for edge in invocation.input_edges:
                edge.for_edge_rows_for_step(claimed_plans)
                rows.append(
                    ArtifactPlanViewRow.for_step(
                        step,
                        callable_name=invocation.function_name,
                        spec=edge.spec,
                        plan=edge.storage_plan,
                    )
                )
            for spec, plan in zip(
                invocation.output_specs,
                invocation.output_plans,
                strict=True,
            ):
                claimed_plans.append(plan)
                rows.append(
                    ArtifactPlanViewRow.for_step(
                        step,
                        callable_name=invocation.function_name,
                        spec=spec,
                        plan=plan,
                    )
                )
        rows.extend(
            ArtifactPlanViewRow.for_step(
                step,
                callable_name="Step plan",
                spec=None,
                plan=plan,
            )
            for plan in (*step.artifact_inputs, *step.artifact_outputs)
            if not any(plan == claimed for claimed in claimed_plans)
        )
        return tuple(rows)

    def with_runtime_notification(
        self,
        notification: RuntimeArtifactAvailableNotification,
    ) -> ArtifactPlanViewModel:
        if self.subject_id is None or notification.event.subject_id != self.subject_id:
            return self
        rows = self.rows
        for address in notification.payload.addresses:
            rows = tuple(
                (
                    row.for_row_with_runtime_notification(address)
                )
                for row in rows
            )
        return replace(self, rows=rows)

    def with_debug_snapshot(self, snapshot: DebugSnapshot) -> ArtifactPlanViewModel:
        if self.step_index != snapshot.cursor.step_index:
            return self
        refs = (
            *snapshot.input_artifact_refs,
            *snapshot.output_artifact_refs,
            *snapshot.preview_refs,
            *snapshot.measurement_refs,
            *snapshot.relationship_refs,
        )
        rows = self.rows
        for ref in refs:
            rows = tuple(
                (
                    row.for_row_with_debug_snapshot(ref, snapshot)
                )
                for row in rows
            )
        return replace(self, rows=rows)


class ArtifactPlanViewWidget(QWidget):
    """Table presentation for one step's compiled artifact occurrences."""

    _headers = (
        "Context",
        "Callable",
        "Direction",
        "Kind",
        "Name",
        "Required",
        "Group",
        "Planned path",
        "Runtime location",
        "Value",
    )

    def __init__(
        self,
        *,
        inspection: CompiledArtifactInspection | None = None,
        step_index: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._inspection = inspection
        self._step_index = step_index
        self._model = self._rebuild_model()
        self._message = QLabel(self)
        self._table = QTableWidget(0, len(self._headers), self)
        self._table.setHorizontalHeaderLabels(self._headers)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setStretchLastSection(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._message)
        layout.addWidget(self._table)
        self._render()

    @property
    def model(self) -> ArtifactPlanViewModel:
        return self._model

    def _rebuild_model(self) -> ArtifactPlanViewModel:
        if self._inspection is None:
            return ArtifactPlanViewModel(step_index=self._step_index)
        if self._step_index is None:
            return ArtifactPlanViewModel(subject_id=self._inspection.subject_id)
        return ArtifactPlanViewModel.from_inspection(
            self._inspection,
            step_index=self._step_index,
        )

    def set_inspection(self, inspection: CompiledArtifactInspection | None) -> None:
        self._inspection = inspection
        self._model = self._rebuild_model()
        self._render()

    def set_step_index(self, step_index: int | None) -> None:
        self._step_index = step_index
        self._model = self._rebuild_model()
        self._render()

    def apply_runtime_notification(
        self,
        notification: RuntimeArtifactAvailableNotification,
    ) -> None:
        self._model = self._model.with_runtime_notification(notification)
        self._render()

    def apply_debug_snapshot(self, snapshot: DebugSnapshot) -> None:
        self._model = self._model.with_debug_snapshot(snapshot)
        self._render()

    def _render(self) -> None:
        rows = self._model.rows
        if self._model.step_index is None:
            message = "No pipeline step selected."
        elif self._model.subject_id is None:
            message = "No compiled artifact plan."
        elif not rows:
            message = "Compiled step has no artifact contracts."
        else:
            message = f"Compiled artifact plan: step {self._model.step_index + 1}"
        self._message.setText(message)
        self._table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = (
                row.context_id,
                row.callable_name,
                row.direction,
                row.artifact_type_name,
                row.artifact_name,
                row.required_text,
                row.group_scope_text,
                row.planned_path,
                row.runtime_location,
                row.value_type,
            )
            for column_index, value in enumerate(values):
                self._table.setItem(
                    row_index,
                    column_index,
                    QTableWidgetItem(value),
                )
        self._table.resizeRowsToContents()



class DualEditorTab(TabLabelDeclarationMixin, str, Enum):
    """Step-editor tab labels, importable without Qt (gallery catalog, agent UI bridge).

    The tabs themselves are the ``StepEditorTab`` classes in
    ``arraypipe.qt.windows.dual_editor_tabs``; each takes its label from here.
    """

    def __new__(cls, value: str, label: str) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.label = label
        return member

    STEP_SETTINGS = ("step_settings", "Step Settings")
    FUNCTION_PATTERN = ("function_pattern", "Function Pattern")
    ARTIFACTS = ("artifacts", "Artifacts")


@cache
def _function_step_form_field_names() -> frozenset[str]:
    """Editable top-level FunctionStep fields, from the constructor signatures."""
    return frozenset(SignatureAnalyzer.analyze(AbstractStep.__init__)) | frozenset(
        SignatureAnalyzer.analyze(FunctionStep.__init__)
    )


def step_relative_form_path(param_name: str) -> tuple[str, ...]:
    """The step-relative path of a form parameter-change signal."""
    path_parts = tuple(part for part in param_name.split(".") if part)
    if len(path_parts) > 1 and path_parts[0] not in _function_step_form_field_names():
        return path_parts[1:]
    return path_parts


class StepSettingsTab(StepEditorTab):
    """The step's own parameters as a form."""

    label = DualEditorTab.STEP_SETTINGS.label

    def build(self) -> ActionTabMaterialization:
        edit = self.edit
        pipeline_config = edit.orchestrator.pipeline_config
        with config_context(pipeline_config), config_context(edit.step):
            self.editor = StepParameterEditorWidget(
                edit.step,
                service_adapter=None,
                color_scheme=self.window.color_scheme,
                pipeline_config=pipeline_config,
                scope_id=edit.scope_id,
                step_index=edit.list_position,
                scope_accent_color=self.window.get_scope_accent_color(),
                render_header=False,
                button_style="compact",
                source_bindings=edit.source_bindings,
                source_binding_context=edit.source_binding_context,
                before_mutation=edit.before_mutation,
            )
        self.editor.form_manager.parameter_changed.connect(self._on_form_parameter_changed)
        return ActionTabMaterialization(self.editor, self.editor.get_action_buttons())

    def form_managers(self):
        return (self.editor.form_manager,)

    def navigation_driver(self):
        return self.editor.window_navigation_driver()

    def code_document_driver(self):
        return self.editor.code_document_driver()

    def apply_scope_accent(self, accent_color: QColor) -> None:
        del accent_color
        tree_style = self.window.get_scope_tree_selection_stylesheet()
        tree = self.editor.hierarchy_tree
        if tree_style and tree:
            tree.setStyleSheet(f"{tree.styleSheet()}\n{tree_style}")
        self.editor.apply_scope_color_scheme(self.window._scope_color_scheme)

    def set_step_index(self, index: int) -> None:
        self.editor.step_index = index

    def release(self) -> None:
        self.editor.tree_helper.cleanup_subscriptions()

    def on_dataset_config_changed(self, event: DatasetConfigChanged) -> None:
        if event.scope_id == self.edit.dataset_scope:
            self.editor.use_pipeline_config(self.edit.orchestrator.pipeline_config)

    def _on_form_parameter_changed(self, param_name: str, value) -> None:
        # A bare callable typed into the form's ``func`` field becomes a function pattern.
        if step_relative_form_path(param_name) == ("func",) and callable(value):
            self.edit.apply_function_pattern(value)


class FunctionPatternTab(StepEditorTab):
    """The step's function pattern as a list of function panes."""

    label = DualEditorTab.FUNCTION_PATTERN.label

    def build(self) -> ActionTabMaterialization:
        edit = self.edit
        self.editor = FunctionListEditorWidget(
            initial_functions=edit.step.func or [],
            context_identifier=edit.step.name,
            service_adapter=None,
            scope_id=edit.scope_id,
            render_header=False,
            button_style="compact",
            scope_index=edit.list_position,
            invocation_badge_provider=edit.function_invocation_badge_provider,
            before_mutation=edit.before_mutation,
        )
        self.editor.refresh_from_context()
        self.editor.apply_selected_pattern_key_from_state()
        self.editor.function_pattern_changed.connect(
            self._on_function_pattern_changed,
            type=Qt.ConnectionType.DirectConnection,
        )
        return ActionTabMaterialization(self.editor, self.editor.get_action_buttons())

    def navigation_driver(self):
        return self.editor.window_navigation_driver()

    def apply_scope_accent(self, accent_color: QColor) -> None:
        del accent_color
        self.editor.set_scope_color_scheme(self.window._scope_color_scheme)

    def write_pending_edits(self) -> None:
        self.edit.apply_function_pattern(self.editor.current_pattern)

    def refresh_from_state(self) -> None:
        pattern = self.edit.function_pattern()
        if self.edit.normalized_function_pattern(self.editor.current_pattern) != pattern:
            self._show_pattern(pattern)
        self.editor.refresh_from_context()

    def set_step_index(self, index: int) -> None:
        self.editor.set_scope_index(index)

    def pipeline_step_replaced(self, step: FunctionStep) -> None:
        pattern = step.func
        if pattern:
            self._show_pattern(pattern)

    def _show_pattern(self, pattern: FunctionSpec) -> None:
        self.editor._initialize_pattern_data(pattern)
        self.editor._populate_function_list()

    def _on_function_pattern_changed(self) -> None:
        edit = self.edit
        pattern = edit.normalized_function_pattern(self.editor.current_pattern)
        if edit.function_pattern() == pattern:
            return
        with ObjectStateRegistry.atomic("edit func"):
            edit.apply_function_pattern(pattern)
        self.window.tab_edited_state(self)


class ArtifactsTab(StepEditorTab):
    """What the compiled plan and the last run produced for this step."""

    label = DualEditorTab.ARTIFACTS.label

    def build(self) -> ActionTabMaterialization:
        self.view = ArtifactPlanViewWidget(
            inspection=self.edit.compiled_inspection(),
            step_index=self.edit.list_position,
        )
        return ActionTabMaterialization(self.view)

    def refresh_from_state(self) -> None:
        # An edited step no longer matches the compiled plan.
        self.view.set_inspection(None)

    def set_step_index(self, index: int) -> None:
        self.view.set_step_index(index)

    def pipeline_step_replaced(self, step: FunctionStep) -> None:
        del step
        self.view.set_inspection(None)

    def on_compiled_state_changed(self, event: CompiledStateChanged) -> None:
        if event.scope_id == self.edit.dataset_scope:
            self.view.set_inspection(event.inspection)

    def on_runtime_artifact_available(self, event: RuntimeArtifactAvailable) -> None:
        notification = event.notification
        if notification.event.subject_id == self.edit.dataset_scope:
            self.view.apply_runtime_notification(notification)

    def on_debug_snapshot_available(self, event: DebugSnapshotAvailable) -> None:
        notification = event.notification
        snapshot = notification.snapshot
        if notification.progress_event.subject_id == self.edit.dataset_scope and snapshot is not None:
            self.view.apply_debug_snapshot(snapshot)
