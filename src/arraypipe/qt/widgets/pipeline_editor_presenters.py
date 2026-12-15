from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from arraypipe.authoring.session.operations.pipelines import (
    AddPipelineStep,
    EditPipelineStep,
    ShowPipelineCode,
)
from arraypipe.axes.axis_declarations import Axis
from arraypipe.config.input_source import InputSource
from arraypipe.config.pipeline_config import ProcessingConfig
from arraypipe.io.pipeline_document import PipelineDocument
from arraypipe.qt.session_rendering import GuiRenderer, OperationPresenter
from arraypipe.qt.widgets.shared.services.pipeline_editor_workflows import PipelineEditorFunctionPresentation
from arraypipe.session.pipelines import PipelineObjectStateBinding
from arraypipe.array_steps.function_step import FunctionSpec, FunctionStep
from objectstate.object_state import ObjectStateRegistry
from pyqt_reactive.widgets.editors.simple_code_editor import SimpleCodeEditorService

from formbridge.services.window_code_document import use_external_code_editor

StepFunctionDeclaration = FunctionSpec | dict[str, FunctionSpec] | None


@dataclass(frozen=True, slots=True)
class StepFunctionTooltipSection:
    """Tooltip section for a step's function declaration."""

    function_presentation: PipelineEditorFunctionPresentation

    def lines(self, func: StepFunctionDeclaration) -> list[str]:
        if not func:
            return ["Function: None"]
        if isinstance(func, list):
            return [self.list_line(func)]
        if callable(func):
            return [f"Function: {self.function_presentation.func_name(func)}"]
        if isinstance(func, dict):
            return [f"Function: Dictionary with {len(func)} routing keys"]
        return []

    def list_line(self, functions: list[Callable]) -> str:
        if len(functions) == 1:
            return f"Function: {self.function_presentation.func_name(functions[0])}"

        func_names = [
            self.function_presentation.func_name(func) for func in functions[:3]
        ]
        if len(functions) > 3:
            func_names.append(f"... +{len(functions) - 3} more")
        return f"Functions: {', '.join(func_names)}"


class StepProcessingTooltipSection:
    """Tooltip section for a step's processing config."""

    def lines(self, processing_config: ProcessingConfig) -> list[str]:
        return [
            self.variable_components_line(processing_config.variable_components),
            f"Group By: {processing_config.group_by_display_label()}",
            self.input_source_line(processing_config.input_source),
        ]

    def variable_components_line(
        self,
        variable_components: list[type[Axis]],
    ) -> str:
        if not variable_components:
            return "Variable Components: None"
        comp_names = [component.name for component in variable_components]
        return f"Variable Components: [{', '.join(comp_names)}]"

    def input_source_line(self, input_source: type[InputSource]) -> str:
        if not input_source:
            return "Input Source: None"
        return f"Input Source: {input_source.name}"


@dataclass(frozen=True, slots=True)
class StepTooltipBuilder:
    """Build the detailed tooltip for one pipeline step."""

    function_section: StepFunctionTooltipSection
    processing_section: StepProcessingTooltipSection = field(
        default_factory=StepProcessingTooltipSection
    )

    @classmethod
    def for_function_presentation(
        cls,
        function_presentation: PipelineEditorFunctionPresentation,
    ) -> StepTooltipBuilder:
        return cls(
            function_section=StepFunctionTooltipSection(function_presentation),
        )

    def build(self, step: FunctionStep) -> str:
        tooltip_lines = [f"Step: {step.name}"]
        tooltip_lines.extend(self.function_section.lines(step.func))
        tooltip_lines.extend(self.processing_section.lines(step.processing_config))

        return "\n".join(tooltip_lines)


class AddPipelineStepPresenter(OperationPresenter):
    operation = AddPipelineStep

    def present(self, renderer: GuiRenderer, request) -> None:
        editor_widget = renderer.main_window.pipeline_editor_widget
        session = editor_widget.session
        scope_id = request.scope_id
        new_step = FunctionStep(
            func=[],
            name=f"Step_{len(session.pipeline_steps(scope_id)) + 1}",
        )
        # The step editor needs a registered step scope while it is open; the
        # pipeline gains the step only when the editor saves.
        ObjectStateRegistry.ensure_baseline_snapshot()
        staged_scope_id = PipelineObjectStateBinding.for_dataset(scope_id).stage_step(
            new_step
        )
        committed = False

        def save(edited_step: FunctionStep) -> None:
            nonlocal committed
            if committed:
                session.pipeline_changed(scope_id)
                return
            session.add_step(scope_id, new_step, edited_step, staged_scope_id)
            committed = True

        def discard() -> None:
            if committed:
                return
            history = ObjectStateRegistry.get_branch_history()
            snapshotted = bool(history and staged_scope_id in history[-1].all_states)
            PipelineObjectStateBinding.for_dataset(scope_id).discard_staged_step(
                staged_scope_id
            )
            if snapshotted:
                ObjectStateRegistry.record_snapshot(
                    f"discard staged step {new_step.name}",
                    staged_scope_id,
                )

        editor = editor_widget.open_step_editor(new_step, is_new=True, on_save=save)
        editor.rejected.connect(discard)


class EditPipelineStepPresenter(OperationPresenter):
    operation = EditPipelineStep

    def present(self, renderer: GuiRenderer, request) -> None:
        editor_widget = renderer.main_window.pipeline_editor_widget
        session = editor_widget.session
        scope_id = request.scope_id
        steps = editor_widget.displayed_steps
        index, step = next(
            (index, step)
            for index, step in enumerate(steps)
            if editor_widget.step_scope_id(step) in request.step_scope_ids
        )
        editor_widget.open_step_editor(
            step,
            is_new=False,
            step_index=index,
            on_save=lambda edited: session.replace_step(scope_id, step, edited),
        )


class ShowPipelineCodePresenter(OperationPresenter):
    operation = ShowPipelineCode

    def present(self, renderer: GuiRenderer, request) -> None:
        del request
        editor_widget = renderer.main_window.pipeline_editor_widget
        SimpleCodeEditorService(editor_widget).edit_code(
            initial_content=editor_widget.code_document_source(clean=True),
            title=editor_widget.code_document_title(),
            callback=editor_widget._handle_edited_code,
            use_external=use_external_code_editor(),
            declaration_type=PipelineDocument,
            code_data={"clean_mode": True},
        )
