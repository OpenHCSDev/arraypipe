"""Invocation-owned lifecycle observer for compiled dataset-scoped steps."""

from __future__ import annotations

from arraypipe.context.processing_context import ExecutingContext
from arraypipe.context.runtime_values import ExecutionScopedValue
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.orchestrator.execution_control import ExecutionControlRequest


class DatasetStepObserver(ExecutionScopedValue):
    """Observe dataset-scoped step lifecycle transitions inside one execution.

    The default implementation is a no-op so domains that do not attach a custom
    observer pay zero overhead. Domains attach a specialized subclass on
    ``ExecutingContext`` inside ``BundleExecutionRequest.create_execution_context``
    instead of smuggling execution hooks through step keyword arguments.
    """

    def before_step(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
    ) -> None:
        """Run immediately before a dataset-scoped step executes."""
        del step_index, step_plan, context

    def after_step(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
    ) -> None:
        """Run after a dataset-scoped step completes and records its outputs."""
        del step_index, step_plan, context

    def on_control_request(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
        request: ExecutionControlRequest,
    ) -> None:
        """Run when a dataset-scoped step requests execution control transfer."""
        del step_index, step_plan, context, request

    def on_step_failed(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
        error: BaseException,
    ) -> None:
        """Run when a dataset-scoped step raises an unhandled failure."""
        del step_index, step_plan, context, error
