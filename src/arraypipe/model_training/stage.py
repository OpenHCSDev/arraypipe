"""A training stage: one step of a model's run, scoped to its run directory.

A stage runs once per model (dataset), reads the run directory through its
runtime context, exchanges paths with other stages as named artifacts, and by
default records its completion so that a rerun of the same run directory skips
it while its function, arguments and inputs are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.callable.callable_declarations import DatasetExecutionScope
from arraypipe.callable.completion_reuse import CompletionReuse, ReuseRecordedCompletion
from arraypipe.pipeline.function_contracts import (
    artifact_inputs,
    artifact_outputs,
    completion_reuse,
    execution_scope,
    runtime_bound_parameters,
    runtime_context_parameter,
)

F = TypeVar("F", bound=Callable)

STAGE_CONTEXT_PARAMETER = "context"
"""The parameter through which a stage receives its runtime context (``context.dataset_root``)."""


def training_stage(
    *,
    inputs: tuple[str | ArtifactSpec, ...] = (),
    outputs: tuple[str | ArtifactSpec, ...] = (),
    reuse: CompletionReuse = ReuseRecordedCompletion(),
) -> Callable[[F], F]:
    """Declare ``func`` as a training stage.

    ``inputs`` and ``outputs`` name the artifacts the stage reads from earlier
    stages and publishes to later ones; a parameter named after an input
    receives ``{model: (payload, ...)}``. ``reuse`` decides whether a recorded
    completion stands in for running the stage again.
    """

    declarations = (
        artifact_outputs(*outputs),
        artifact_inputs(*inputs),
        runtime_context_parameter(STAGE_CONTEXT_PARAMETER),
        runtime_bound_parameters(RuntimeArtifactBatch),
        execution_scope(DatasetExecutionScope()),
        completion_reuse(reuse),
    )

    def decorator(func: F) -> F:
        for declare in declarations:
            func = declare(func)
        return func

    return decorator
