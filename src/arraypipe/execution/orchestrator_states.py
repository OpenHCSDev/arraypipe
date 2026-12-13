from __future__ import annotations

from typing import ClassVar

from arraypipe.registry import KeyedAutoRegistry



class OrchestratorState(KeyedAutoRegistry, registry_key="name"):
    """One lifecycle state of a dataset's orchestrator.

    Each state is a subclass declaring what it allows; ``name`` is its spelling
    on the wire and in status text.
    """

    name: ClassVar[str]
    status_prefix: ClassVar[str]
    has_completed_initialization: ClassVar[bool] = True
    skips_initialization: ClassVar[bool] = False
    allows_execution: ClassVar[bool] = False
    resets_to_ready_on_invalidation: ClassVar[bool] = True
    counts_as_initialized_ready: ClassVar[bool] = False
    counts_as_init_failed: ClassVar[bool] = False

    @classmethod
    def initialized_orchestrator(cls, orchestrator):
        """Dispatch behavior for _get_current_orchestrator."""
        return orchestrator


class OrchestratorCreated(OrchestratorState):
    """The orchestrator exists and is not initialized."""

    name = "created"
    has_completed_initialization = False
    resets_to_ready_on_invalidation = False
    status_prefix = ""

    @classmethod
    def initialized_orchestrator(cls, orchestrator):
        return None


class OrchestratorReady(OrchestratorState):
    """Initialized and ready for compilation."""

    name = "ready"
    skips_initialization = True
    resets_to_ready_on_invalidation = False
    counts_as_initialized_ready = True
    status_prefix = "✓ Init"


class OrchestratorCompiled(OrchestratorState):
    name = "compiled"
    skips_initialization = True
    allows_execution = True
    status_prefix = "✓ Compiled"


class OrchestratorExecuting(OrchestratorState):
    name = "executing"
    status_prefix = "🔄 Executing"


class OrchestratorCompleted(OrchestratorState):
    name = "completed"
    skips_initialization = True
    allows_execution = True
    status_prefix = "✅ Complete"


class OrchestratorInitFailed(OrchestratorState):
    name = "init_failed"
    has_completed_initialization = False
    resets_to_ready_on_invalidation = False
    counts_as_init_failed = True
    status_prefix = "❌ Init Failed"


class OrchestratorCompileFailed(OrchestratorState):
    name = "compile_failed"
    status_prefix = "❌ Compile Failed"


class OrchestratorExecFailed(OrchestratorState):
    name = "exec_failed"
    status_prefix = "❌ Exec Failed"
