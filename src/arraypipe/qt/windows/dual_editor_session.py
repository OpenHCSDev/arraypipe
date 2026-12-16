"""What the step editor edits (``StepEdit``) and the family its tabs belong to."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, cast

from pyqt_reactive.windows.tabbed_editor_window import (
    EditedObject,
    EditorTab,
    SaveRefused,
)

from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.execution.session_events import SessionEventObserver
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.source.source_binding_context import SourceBindingContext
from arraypipe.array_steps.function_step import FunctionStep
from arraypipe.array_pipeline.artifact_inspection import CompiledArtifactInspection
import copy
from dataclasses import field
from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.session.step_scopes import build_step_scope_id
from arraypipe.array_steps.function_step import FunctionSpec
from objectstate import ObjectState, ObjectStateEditSession, ObjectStateRegistry

logger = logging.getLogger(__name__)


def _nothing_to_do(*_args: object) -> None:
    """Default for the hooks a caller may leave out."""


class StepEditorTab(SessionEventObserver, EditorTab):
    """A tab of the step editor. Subclass it to add a tab; the window needs no change."""

    @property
    def edit(self) -> StepEdit:
        return cast(StepEdit, self.window.edited)

    def set_step_index(self, index: int) -> None:
        """The step moved to another position in its pipeline."""
        del index

    def pipeline_step_replaced(self, step: FunctionStep) -> None:
        """Another editor replaced the pipeline's step object with ``step``."""
        del step


@dataclass(eq=False)
class StepEdit(EditedObject):
    """One ``FunctionStep`` of a dataset's pipeline while it is being edited."""

    pipeline_step: FunctionStep
    dataset_scope: str
    step: FunctionStep = field(init=False)
    _scope_id: str = field(init=False)
    _state: ObjectState = field(init=False)

    tab_family: ClassVar[type[EditorTab]] = StepEditorTab

    orchestrator: PipelineOrchestrator
    is_new: bool = False
    list_position: int | None = None
    on_save: Callable[[FunctionStep], None] = _nothing_to_do
    before_mutation: Callable[[], None] = _nothing_to_do
    source_bindings: SourceBindingsConfig | None = None
    source_binding_context: SourceBindingContext | None = None
    function_invocation_badge_provider: Callable[[str, int, Callable], str | None] | None = None
    compiled_artifact_inspection_provider: Callable[
        [str], CompiledArtifactInspection | None
    ] = _nothing_to_do

    def title(self) -> str:
        name = str(self._state.get_current_values()["name"])
        if self.list_position is not None:
            name = f"{self.list_position + 1}. {name}"
        return f"{'New' if self.is_new else 'Edit'} Step: {name}"

    def save_label(self) -> str:
        return "Create" if self.is_new else "Save"

    def require_mutation_allowed(self) -> None:
        self.before_mutation()

    def compiled_inspection(self) -> CompiledArtifactInspection | None:
        """The dataset's current compiled artifact inspection, if it has been compiled."""
        return self.compiled_artifact_inspection_provider(self.dataset_scope)

    def save(self) -> FunctionStep:
        saved = self.object_session().to_object(update_delegate=False)
        step_name = saved.name
        if not step_name or not step_name.strip():
            raise SaveRefused("Step name cannot be empty.")
        self.is_new = False
        self.step = saved
        self.pipeline_step = saved
        self.on_save(saved)
        return saved

    def __post_init__(self) -> None:
        self.step = copy.deepcopy(self.pipeline_step)
        self._scope_id = build_step_scope_id(self.dataset_scope, self.step)
        state = ObjectStateRegistry.get_by_scope(self._scope_id)
        if state is None:
            raise RuntimeError(
                f"ObjectState not found for scope_id={self._scope_id}. "
                "Register the step's ObjectState before opening an edit session. "
                f"Registry has: {[s.scope_id for s in ObjectStateRegistry.get_all()]}"
            )
        self._state = state

    @property
    def scope_id(self) -> str:
        return self._scope_id

    @property
    def state(self) -> ObjectState:
        return self._state

    def object_session(self) -> ObjectStateEditSession[FunctionStep]:
        """The ObjectState edit boundary for this step."""
        return ObjectStateEditSession(
            state_provider=lambda: self._state,
            fallback_object=self.step,
            expected_type=FunctionStep,
        )

    def function_pattern(self) -> FunctionSpec:
        """The function pattern the ObjectState currently holds."""
        return cast(FunctionSpec, self.object_session().parameter_value("func"))

    @staticmethod
    def normalized_function_pattern(pattern: FunctionSpec) -> FunctionSpec:
        return cast(
            FunctionSpec,
            FunctionStepTransportAuthority.normalize_function_spec(pattern),
        )

    def apply_function_pattern(self, pattern: FunctionSpec) -> FunctionSpec:
        """Normalize a function pattern and write it to the ObjectState."""
        normalized = self.normalized_function_pattern(pattern)
        self.object_session().update_parameter("func", normalized)
        return normalized
