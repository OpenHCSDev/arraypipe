"""Own a microbatch's live derivative graph across scheduled operations."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType

from arraypipe.context.runtime_values import ExecutionScopedValue, ProcessLocalValue


class BackwardGraph(ProcessLocalValue, ABC):
    """A fresh, exclusively owned graph; its backend owns differentiation."""

    @abstractmethod
    def backward(self) -> None:
        """Apply this graph's derivative once; do not retain it as an output."""


class GradientUpdate(ProcessLocalValue, ABC):
    """Apply and reset the caller's accumulated gradients as one backend operation.

    The caller supplies the same exclusively owned backend state as the graphs.
    Parameter groups, clipping, scaling and optimizer math remain backend choices.
    A failure after any mutation requires recovery of all coupled state; retrying
    this operation is not recovery.
    """

    @abstractmethod
    def apply(self) -> None:
        """Apply accumulated gradients and reset that gradient window."""


class AutogradState:
    """Admission state for one execution-local derivative operation."""

    def enter(self) -> "AutogradState":
        raise RuntimeError("This autograd execution cannot be entered again")

    def capture(self, graph: BackwardGraph) -> "AutogradState":
        raise RuntimeError(f"Cannot capture a graph in {type(self).__name__}")

    def take_graph(self) -> BackwardGraph:
        raise RuntimeError(f"No pending graph in {type(self).__name__}")

    def begin_update(self) -> "AutogradState":
        raise RuntimeError(f"No completed gradient window in {type(self).__name__}")

    def finish(self) -> None:
        raise RuntimeError("Autograd execution has no active scope to finish")

    def abort(self) -> None:
        raise RuntimeError("Autograd execution has no active scope to abort")


class UnenteredAutograd(AutogradState):
    def enter(self) -> AutogradState:
        return ReadyAutograd()


class ActiveAutograd(AutogradState):
    def finish(self) -> None:
        """An idle scope has no pending derivative work."""

    def abort(self) -> None:
        """Preserve the escaping operation failure without admitting more work."""


class ReadyAutograd(ActiveAutograd):
    def capture(self, graph: BackwardGraph) -> AutogradState:
        return PendingAutograd(graph)


class DifferentiatedAutograd(ReadyAutograd):
    """Completed backward permits accumulation or one gradient update."""

    def begin_update(self) -> AutogradState:
        return UnfinishedGradientUpdate()


@dataclass
class PendingAutograd(ActiveAutograd):
    graph: BackwardGraph

    def take_graph(self) -> BackwardGraph:
        return self.graph

    def finish(self) -> None:
        raise RuntimeError("Execution ended with an unconsumed derivative graph")


class UnfinishedBackward(ActiveAutograd):
    def finish(self) -> None:
        raise RuntimeError("A failed backward cannot be treated as completed execution")


class UnfinishedGradientUpdate(ActiveAutograd):
    def finish(self) -> None:
        raise RuntimeError("A failed gradient update cannot be treated as completed execution")


class ClosedAutograd(AutogradState):
    """Released execution; graph admission and differentiation remain unavailable."""


class MicrobatchAutograd(ExecutionScopedValue):
    """Retain a fresh graph between operations, without recording or transporting it.

    A backward failure can leave partial gradients. Mark the execution unfinished
    before calling the backend, so neither another capture nor backward can retry
    it. A future recovery operation must restore all coupled training state; this
    owner supplies no such recovery. Successful backward releases the graph and
    admits the next microbatch. Backend scaling/distribution belongs to the graph.
    Completed derivatives also admit one caller-supplied gradient update. The update
    resets its backend gradient window; capture/backward can then open the next one.
    No update is admitted before backward, while a graph is pending, after an update
    without another backward, or after a failed backend operation.
    """

    def __init__(self) -> None:
        self._state: AutogradState = UnenteredAutograd()

    def __enter__(self) -> "MicrobatchAutograd":
        self._state = self._state.enter()
        return self

    def capture(self, graph: BackwardGraph) -> None:
        self._state = self._state.capture(graph)

    def backward(self) -> None:
        graph = self._state.take_graph()
        with self._operation(
            unfinished=UnfinishedBackward(),
            completed=DifferentiatedAutograd(),
        ):
            graph.backward()

    def apply_update(self, update: GradientUpdate) -> None:
        with self._operation(
            unfinished=self._state.begin_update(),
            completed=ReadyAutograd(),
        ):
            update.apply()

    @contextmanager
    def _operation(
        self,
        *,
        unfinished: AutogradState,
        completed: AutogradState,
    ) -> Iterator[None]:
        self._state = unfinished
        yield
        self._state = completed

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        previous = self._state
        self._state = ClosedAutograd()
        if exc is None:
            previous.finish()
        else:
            previous.abort()
