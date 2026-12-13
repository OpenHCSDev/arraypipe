"""Shared pollable state-surface base for ArrayPipe PyQt UI bridge providers."""

from __future__ import annotations

import hashlib
from abc import abstractmethod
from dataclasses import replace
from typing import Any, ClassVar

from formbridge.bridge.contracts import (
    UiBridgeSnapshotProviderABC,
    UiOwnedStateSurfaceDeclaration,
    UiStateSurfaceProviderABC,
)
from formbridge.bridge.dto import (
    UiStateSurfaceDocument,
    UiStateSurfaceRequest,
    UiStateSurfaceSummary,
)
from formbridge.contracts import AgentError
from formbridge.selection import AllItems, SelectedItems
from objectstate.object_state import ObjectStateRegistry
from python_introspect import to_jsonable

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.ui_bridge import ArrayPipeUiStateSurfaceState


UI_STATE_PROJECTION_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)


class ArrayPipeUiStateSurfaceProvider(UiStateSurfaceProviderABC):
    """Shared summary, state-builder, read, revision-hash, error-envelope, and document owner."""

    projection_errors: ClassVar[tuple[type[Exception], ...]] = (
        UI_STATE_PROJECTION_ERRORS
    )
    state_label: ClassVar[str] = "UI state"
    state_class: ClassVar[type[ArrayPipeUiStateSurfaceState]]
    supported_selection_modes: ClassVar[tuple[str, ...]] = (
        SelectedItems.name,
        AllItems.name,
    )

    def __init__(
        self,
        manager: Any,
        *,
        snapshot_provider: UiBridgeSnapshotProviderABC,
    ) -> None:
        self._manager = manager
        self._snapshot_provider = snapshot_provider

    @classmethod
    @abstractmethod
    def _state_declaration(cls) -> UiOwnedStateSurfaceDeclaration: ...

    @abstractmethod
    def _summary_counts(self) -> tuple[int, int]: ...

    @abstractmethod
    def _project_state(self, selection_mode: str) -> Any: ...

    @abstractmethod
    def _revision_parts(
        self,
        state: Any,
        selection_mode: str,
    ) -> tuple[object, ...]: ...

    def summary(self) -> UiStateSurfaceSummary:
        current_selection_count, total_scope_count = self._summary_counts()
        return UiStateSurfaceSummary(
            schema_version=SCHEMA_VERSION,
            identity=self.identity.as_surface_identity(),
            title=self.identity.title,
            widget_id=self.identity.widget_id,
            readable=True,
            supported_selection_modes=self.supported_selection_modes,
            current_selection_count=current_selection_count,
            total_scope_count=total_scope_count,
        )

    def _build_state(self, **fields: Any) -> Any:
        return self.state_class(
            schema_version=SCHEMA_VERSION,
            summary=self.summary(),
            object_state_token=ObjectStateRegistry.get_token(),
            **fields,
        )

    def _build_error_state(
        self,
        selection_mode: str,
        errors: tuple[AgentError, ...],
    ) -> ArrayPipeUiStateSurfaceState:
        del selection_mode
        return self.state_class.unavailable(
            schema_version=SCHEMA_VERSION,
            summary=self.summary(),
            object_state_token=ObjectStateRegistry.get_token(),
            selected_scope_ids=(),
            current_revision_token=self._snapshot_provider.revision_token(
                self.identity.revision_key
            ),
            current_snapshot=self._snapshot_provider.current_snapshot(),
            errors=errors,
        )

    def read(self, request: UiStateSurfaceRequest) -> UiStateSurfaceDocument:
        selection_mode = request.resolved_selection_mode(AllItems)
        try:
            state = self._project_state(selection_mode)
        except self.projection_errors as exc:
            return self._state_error(
                request,
                (AgentError.from_exception("ui_state_surface_read_failed", exc),),
            )

        revision_token = self._revision_token(state, selection_mode=selection_mode)
        state = replace(
            state,
            current_revision_token=revision_token,
            current_snapshot=self._snapshot_provider.current_snapshot(),
            unchanged=request.base_revision_token == revision_token,
        )
        return self._document_from_state(state, selection_mode=selection_mode)

    def _revision_token(self, state: Any, *, selection_mode: str) -> str:
        parts = (
            self.identity.revision_key,
            str(state.object_state_token),
            self._snapshot_provider.current_branch_head_snapshot_id(),
            str(ObjectStateRegistry.get_current_snapshot_index()),
            *self._revision_parts(state, selection_mode),
        )
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()

    def _state_error(
        self,
        request: UiStateSurfaceRequest,
        errors: tuple[AgentError, ...],
    ) -> UiStateSurfaceDocument:
        selection_mode = request.resolved_selection_mode(AllItems)
        state = self._build_error_state(selection_mode, errors)
        return self._document_from_state(state, selection_mode=selection_mode)

    @classmethod
    def _document_from_state(
        cls,
        state: Any,
        *,
        selection_mode: str,
    ) -> UiStateSurfaceDocument:
        payload = to_jsonable(state)
        if not isinstance(payload, dict):
            raise TypeError(
                f"{cls.state_label} payload did not serialize to an object."
            )
        return UiStateSurfaceDocument(
            schema_version=state.schema_version,
            summary=state.summary,
            payload_schema=cls._state_declaration().payload_schema,
            payload=payload,
            current_revision_token=state.current_revision_token,
            current_snapshot=state.current_snapshot,
            selection_mode=selection_mode,
            selected_scope_ids=state.selected_scope_ids,
            unchanged=state.unchanged,
            warnings=state.warnings,
            errors=state.errors,
        )


class SelectionScopedUiStateSurfaceProvider(ArrayPipeUiStateSurfaceProvider):
    """State surface provider whose error payload records the resolved selection mode."""

    def _build_error_state(
        self,
        selection_mode: str,
        errors: tuple[AgentError, ...],
    ) -> ArrayPipeUiStateSurfaceState:
        return replace(
            super()._build_error_state(selection_mode, errors),
            selection_mode=selection_mode,
        )
