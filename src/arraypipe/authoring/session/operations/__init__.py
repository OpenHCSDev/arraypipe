"""Session operations: one declaration per thing a client can ask the session to do.

Each operation is a :class:`SessionOperation` subclass. The same class is a
GUI button (label, tooltip), a UI-bridge action (``operation_id``) and, unless
it only presents something, an MCP tool derived from it in
``openhcs.agent.capabilities``. Operations ask the session for everything;
they keep no state.
"""
from __future__ import annotations


from abc import abstractmethod
from dataclasses import replace
from typing import ClassVar

from arraypipe.registry import DescribedSideEffectsMixin
from arraypipe.session.session import Session
from arraypipe.session.session_policies import Operation
from metaclass_registry import AutoRegisterMeta, LazyDiscoveryDict, RegistryConfig

from formbridge.contracts import AgentError, AgentWarning
from arraypipe.agent.dto.session import NoArgumentsRequest, SessionOperationResult


_SESSION_OPERATIONS = LazyDiscoveryDict(enable_cache=False)


class SkipIfNoKeyLabelMixin:
    """Shared __skip_if_no_key__, label, tooltip declarations."""

    __skip_if_no_key__ = True
    label: ClassVar[str]
    tooltip: ClassVar[str]
    confirmation_required: ClassVar[bool] = True


class SessionOperation(
    DescribedSideEffectsMixin,
    SkipIfNoKeyLabelMixin,
    Operation,
    metaclass=AutoRegisterMeta,
    registry_config=RegistryConfig(registry_dict=_SESSION_OPERATIONS, key_attribute='operation_id', skip_if_no_key=True, registry_name='session operation', discovery_package=__name__),
):
    """One thing a client can ask the session to do."""

    __registry__ = _SESSION_OPERATIONS
    __registry_key__ = "operation_id"

    operation_id: ClassVar[str]
    """Boundary id: the UI-bridge action id and the MCP tool's suffix."""
    request: ClassVar[type] = NoArgumentsRequest
    result: ClassVar[type] = SessionOperationResult
    warnings: ClassVar[tuple[AgentWarning, ...]] = ()
    """Caveats every result of this operation carries."""
    selection_mode: ClassVar[str] = "selected"
    """How a renderer fills ``scope_ids``: from the "selected" or "current" rows."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @classmethod
    def all(cls) -> tuple[type[SessionOperation], ...]:
        return tuple(cls.__registry__.values())

    @classmethod
    def named(cls, operation_id: str) -> type[SessionOperation]:
        try:
            return cls.__registry__[operation_id]
        except KeyError:
            raise ValueError(f"Unknown session operation: {operation_id!r}") from None

    def resolved(self) -> SessionOperation:
        """The operation a button bound to this one runs now (default: itself)."""

        return self

    def button_label(self) -> str:
        return self.label

    def available(self, request: object) -> AgentError | None:
        """Why the operation cannot run now, or ``None`` when it can."""

        del request
        return None

    def selection_request_args(
        self,
        scope_ids: tuple[str, ...],
    ) -> tuple[object, ...]:
        """Positional arguments supplied to ``self.request`` for the given row selection."""
        del scope_ids
        return ()

    def request_for_selection(
        self,
        scope_ids: tuple[str, ...],
    ) -> object:
        """The request a renderer sends for the given row selection."""

        return self.request(*self.selection_request_args(scope_ids))

    @abstractmethod
    def run(self, request: object) -> SessionOperationResult: ...

    def invoke(self, request: object) -> SessionOperationResult:
        """Check availability, then run."""

        error = self.available(request)
        if error is not None:
            return self.rejected(error)
        try:
            return self.run(request)
        except (OSError, TimeoutError, LookupError, RuntimeError, TypeError, ValueError) as exc:
            return self.rejected(
                AgentError.from_exception(f"{self.operation_id}_failed", exc)
            )

    def _build_result(
        self,
        status: str,
        *,
        scope_ids: tuple[str, ...] = (),
    ) -> SessionOperationResult:
        return SessionOperationResult(
            operation_id=self.operation_id,
            status=status,
            target_scope_ids=scope_ids,
            event_sequence=self.session.event_log.last_sequence,
            warnings=self.warnings,
        )

    def completed(
        self,
        scope_ids: tuple[str, ...] = (),
    ) -> SessionOperationResult:
        return self._build_result("completed", scope_ids=scope_ids)

    def accepted(
        self,
        scope_ids: tuple[str, ...] = (),
    ) -> SessionOperationResult:
        """Work continues in the background; follow the session's events."""

        return self._build_result("accepted", scope_ids=scope_ids)

    def rejected(self, error: AgentError) -> SessionOperationResult:
        return replace(
            self._build_result("rejected"),
            warnings=(),
            errors=(error,),
        )

    def handle_dispatch(self, owner):
        """Dispatch behavior for dispatch."""
        return self.request_for_selection(owner._selection())

    def handle_request_for(self, owner) -> object | None:
        """Dispatch behavior for request_for."""
        return self.request_for_selection(owner.selection_scope_ids())


class HeadlessOperation(SessionOperation):
    """An operation any session runs, so MCP exposes it as a tool."""


class RendererOperation(SessionOperation):
    """An operation that asks the attached renderer to present something."""

    confirmation_required = False

    def available(self, request: object) -> AgentError | None:
        error = super().available(request)
        if error is not None:
            return error
        if not self.session.renderer.presents(type(self)):
            return AgentError(
                code="renderer_required",
                message=f"{self.label} needs a renderer; this session has none.",
            )
        return self.session.renderer.unavailable_reason(type(self), request)

    def run(self, request: object) -> SessionOperationResult:
        self.session.renderer.present(type(self), request)
        return self.completed()


class EditRendererOperation(RendererOperation):
    """A renderer edit operation that opens an editor requiring confirmation."""

    label = "Edit"
    confirmation_required = True


class ShowCodeOperation(RendererOperation):
    """A renderer operation that opens a Python code document window."""

    label = "Code"
    side_effects = ("opens_code_document_window",)
