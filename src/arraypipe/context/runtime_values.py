"""Typed runtime values, owned by a step or one executing context.

Execution values are constructed after compilation and closed with their execution.
They never become authored arguments or part of a recorded completion's identity.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from types import TracebackType
from typing import ClassVar, Generic, NoReturn, Protocol, Self, SupportsIndex, TypeVar

from python_introspect import RuntimeParameterDeclarationABC

_Value = TypeVar("_Value")
_StoredValue = TypeVar("_StoredValue")


class RuntimeValues(Generic[_StoredValue]):
    """One instance per declared type within the owning runtime scope."""

    def __init__(self) -> None:
        self._values: dict[type[_StoredValue], _StoredValue] = {}

    def _create(self, factory: Callable[[], _StoredValue]) -> _StoredValue:
        return factory()

    def value(
        self,
        value_type: type[_StoredValue],
        *,
        factory: Callable[[], _StoredValue] | None = None,
    ) -> _StoredValue:
        if value_type not in self._values:
            builder = value_type if factory is None else factory
            self._values[value_type] = self._create(builder)
        return self._values[value_type]


class StepRuntimeValues(RuntimeValues[object]):
    """Transient values shared by consumers of one FunctionStep invocation."""

    def replace(self, value_type: type[_Value], value: _Value) -> None:
        self._values[value_type] = value


class ProcessLocalValue:
    """Live resources cross step boundaries, never serialization boundaries."""

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        del protocol
        raise TypeError(f"{type(self).__qualname__} is execution-local and cannot be serialized")


class ExecutionScopedValue(ProcessLocalValue, AbstractContextManager):
    """A live value whose enter/exit belong to one executing context.

    Subclasses acquire their resources in ``__enter__`` and release them in
    ``__exit__``. Exits must not suppress execution failures. Successful completion
    and failure cleanup are separate decisions made by that owner.
    """

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


class _RuntimeExecutionValueProvider(Protocol):
    def runtime_execution_value(self, value_type: type[_Value]) -> _Value: ...


class ExecutionRuntimeParameter(ExecutionScopedValue, RuntimeParameterDeclarationABC):
    """An ``ExecutionScopedValue`` that can be declared via ``runtime_bound_parameters``.

    Domains attach live process-local runtimes (such as a training loop runtime or
    an external execution engine) to ``ExecutingContext`` once per bundle execution;
    callables declaring this type receive the bound instance by its declared
    ``parameter_name`` with compile-time ABI verification.
    """

    parameter_name: ClassVar[str | None] = None

    @classmethod
    def bind_dataset_scoped_kwarg(
        cls,
        runtime_kwargs: dict[str, object],
        owner_context: _RuntimeExecutionValueProvider,
    ) -> None:
        """Bind this execution-scoped value from the owning executing context."""
        runtime_kwargs[cls.require_parameter_name()] = (
            owner_context.runtime_execution_value(cls)
        )

    @classmethod
    def require_parameter_name(cls) -> str:
        name = cls.parameter_name
        if not isinstance(name, str) or not name.strip():
            raise TypeError(
                f"{cls.__name__} must declare a non-empty class attribute 'parameter_name'."
            )
        return name

    @classmethod
    def parameter(cls) -> inspect.Parameter:
        return inspect.Parameter(
            cls.require_parameter_name(),
            inspect.Parameter.KEYWORD_ONLY,
            annotation=cls,
        )


class ExecutionValueScope:
    """The admission state of an execution's live values."""

    def enter(self) -> ExecutionValueScope:
        raise RuntimeError("This executing context cannot be entered again.")

    def value(
        self,
        value_type: type[ExecutionScopedValue],
        *,
        factory: Callable[[], ExecutionScopedValue] | None = None,
    ) -> ExecutionScopedValue:
        raise RuntimeError("Execution values require an active executing context.")

    def close(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        raise RuntimeError("Execution values have no active scope to close.")


class PendingExecutionValues(ExecutionValueScope):
    """The executing context has not entered its resource lifetime yet."""

    def enter(self) -> ExecutionValueScope:
        return ActiveExecutionValues()


class ActiveExecutionValues(RuntimeValues[ExecutionScopedValue], ExecutionValueScope):
    """Entered values unwind in reverse acquisition order, including on failure."""

    def __init__(self) -> None:
        super().__init__()
        self._stack = ExitStack()

    def _create(
        self,
        factory: Callable[[], ExecutionScopedValue],
    ) -> ExecutionScopedValue:
        return self._stack.enter_context(factory())

    def close(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self._stack.__exit__(exc_type, exc, traceback)
        finally:
            self._values.clear()


class ClosedExecutionValues(ExecutionValueScope):
    """This executing context's resource lifetime has ended."""
