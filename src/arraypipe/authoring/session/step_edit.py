"""FunctionStep edit state shared by pipeline authoring interfaces."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import cast

from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.session.step_scopes import build_step_scope_id
from arraypipe.array_steps.function_step import FunctionSpec, FunctionStep
from objectstate import ObjectState, ObjectStateEditSession
from objectstate.object_state import ObjectStateRegistry


@dataclass(frozen=True, slots=True)
class StepEditorStateRequest:
    """Required ObjectState lookup for opening a step editor."""

    scope_id: str | None

    def resolve(self) -> ObjectState:
        if self.scope_id is None:
            raise RuntimeError(
                "Step editing requires a scope_id. "
                "Register the step's ObjectState before opening an edit session."
            )

        state = ObjectStateRegistry.get_by_scope(self.scope_id)
        if state is None:
            raise RuntimeError(
                f"ObjectState not found for scope_id={self.scope_id}. "
                "Register the step's ObjectState before opening an edit session. "
                f"Registry has: {[s.scope_id for s in ObjectStateRegistry.get_all()]}"
            )
        return state


@dataclass(eq=False, kw_only=True)
class StepEditState:
    """An isolated step clone and its registered ObjectState editing boundary."""

    pipeline_step: FunctionStep
    dataset_scope: str
    step: FunctionStep = field(init=False)
    _scope_id: str = field(init=False)
    _state: ObjectState = field(init=False)

    def __post_init__(self) -> None:
        self.step = copy.deepcopy(self.pipeline_step)
        self._scope_id = build_step_scope_id(self.dataset_scope, self.step)
        self._state = StepEditorStateRequest(self._scope_id).resolve()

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
