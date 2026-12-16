from __future__ import annotations

from typing import ClassVar

from arraypipe.registry import KeyedAutoRegistry



class PrefixedNamedState(KeyedAutoRegistry):
    """Shared base for named execution/orchestrator states carrying a status prefix."""

    name: ClassVar[str]
    status_prefix: ClassVar[str]


class OrchestratorState(PrefixedNamedState, registry_key="name"):
    """One lifecycle state of a dataset's orchestrator.

    Each state is a subclass declaring what it allows; ``name`` is its spelling
    on the wire and in status text.
    """

    has_completed_initialization: ClassVar[bool] = True
    allows_execution: ClassVar[bool] = False
    counts_as_initialized_ready: ClassVar[bool] = False
    counts_as_init_failed: ClassVar[bool] = False

    @classmethod
    def initialized_orchestrator(cls, orchestrator):
        """Dispatch behavior for _get_current_orchestrator."""
        return orchestrator

    @classmethod
    def require_created(cls, message: str) -> None:
        """Fail loud unless this state is the initial pre-init created state."""
        raise RuntimeError(message)

    @classmethod
    def on_compilation_invalidated(cls, session, scope_id: str) -> None:
        """Reset an already-compiled/executed dataset back to ready on invalidation."""
        session.set_dataset_state(scope_id, OrchestratorReady)

    @classmethod
    async def initialize_dataset(cls, session, scope_id: str, scope, orchestrator, run_init) -> None:
        """Initialize this dataset in the session when not already initialized."""
        await run_init()


class NoResetOnInvalidationState(OrchestratorState):
    """Orchestrator state that does not reset back to ready on invalidation."""

    @classmethod
    def on_compilation_invalidated(cls, session, scope_id: str) -> None:
        del session, scope_id


class SkipsInitOrchestratorState(OrchestratorState):
    """Initialized orchestrator state that skips re-initialization."""

    @classmethod
    async def initialize_dataset(cls, session, scope_id: str, scope, orchestrator, run_init) -> None:
        del scope, run_init
        session.adopt_initialized_workspace(scope_id, orchestrator)


class UninitializedOrchestratorState(NoResetOnInvalidationState):
    """Orchestrator state before initialization has succeeded."""

    has_completed_initialization = False


class ExecutableOrchestratorState(SkipsInitOrchestratorState):
    """Initialized orchestrator state that may skip initialization and execute."""

    allows_execution = True


class OrchestratorCreated(UninitializedOrchestratorState):
    """The orchestrator exists and is not initialized."""

    name = "created"
    status_prefix = ""

    @classmethod
    def initialized_orchestrator(cls, orchestrator):
        return None

    @classmethod
    def require_created(cls, message: str) -> None:
        del message


class OrchestratorReady(SkipsInitOrchestratorState, NoResetOnInvalidationState):
    """Initialized and ready for compilation."""

    name = "ready"
    counts_as_initialized_ready = True
    status_prefix = "✓ Init"


class OrchestratorCompiled(ExecutableOrchestratorState):
    name = "compiled"
    status_prefix = "✓ Compiled"


class OrchestratorExecuting(OrchestratorState):
    name = "executing"
    status_prefix = "🔄 Executing"


class OrchestratorCompleted(ExecutableOrchestratorState):
    name = "completed"
    status_prefix = "✅ Complete"


class OrchestratorInitFailed(UninitializedOrchestratorState):
    name = "init_failed"
    counts_as_init_failed = True
    status_prefix = "❌ Init Failed"


class OrchestratorCompileFailed(OrchestratorState):
    name = "compile_failed"
    status_prefix = "❌ Compile Failed"


class OrchestratorExecFailed(OrchestratorState):
    name = "exec_failed"
    status_prefix = "❌ Exec Failed"
