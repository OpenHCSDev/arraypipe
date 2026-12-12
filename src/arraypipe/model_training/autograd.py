"""Own a microbatch's live derivative graph across scheduled operations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType

from arraypipe.context.runtime_values import ExecutionScopedValue, ProcessLocalValue


class BackwardGraph(ProcessLocalValue, ABC):
    """A fresh, exclusively owned graph; its backend owns differentiation."""

    @abstractmethod
    def backward(self) -> None:
        """Apply this graph's derivative once; do not retain it as an output."""


class AutogradState:
    """Admission state for one execution-local derivative operation."""

    def enter(self) -> "AutogradState":
        raise RuntimeError("This autograd execution cannot be entered again")

    def capture(self, graph: BackwardGraph) -> "AutogradState":
        raise RuntimeError(f"Cannot capture a graph in {type(self).__name__}")

    def take_graph(self) -> BackwardGraph:
        raise RuntimeError(f"No pending graph in {type(self).__name__}")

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


class ClosedAutograd(AutogradState):
    """Released execution; graph admission and differentiation remain unavailable."""


class MicrobatchAutograd(ExecutionScopedValue):
    """Retain a fresh graph between operations, without recording or transporting it.

    A backward failure can leave partial gradients. Mark the execution unfinished
    before calling the backend, so neither another capture nor backward can retry
    it. A future recovery operation must restore all coupled training state; this
    owner supplies no such recovery. Successful backward releases the graph and
    admits the next microbatch. Backend scaling/distribution belongs to the graph.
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
        self._state = UnfinishedBackward()
        graph.backward()
        self._state = ReadyAutograd()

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
