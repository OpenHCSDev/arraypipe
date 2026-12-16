"""FunctionStep edit state shared by pipeline authoring interfaces."""

from __future__ import annotations

from dataclasses import dataclass

from objectstate import ObjectState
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


