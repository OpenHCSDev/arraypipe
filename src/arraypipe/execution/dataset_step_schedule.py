"""Invocation-owned ordering of compiled dataset operations."""

from collections.abc import Iterator, Sequence

from arraypipe.context.runtime_values import ExecutionScopedValue


class DatasetStepSchedule(ExecutionScopedValue):
    """Run each declared operation once unless the invocation supplies a schedule.

    A specialized schedule can repeat compiled operations while their executing
    context retains its live resources. Every yielded operation still enters a
    fresh step scope and passes through the existing completion, observation and
    failure boundaries. Mutable runtime state is not a recorded input: callers
    using it must declare the appropriate non-reusing completion policy.
    """

    def step_indexes(self, declared_indexes: Sequence[int]) -> Iterator[int]:
        yield from declared_indexes
