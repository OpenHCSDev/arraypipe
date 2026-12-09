"""A training stage: one step of a model's run, scoped to its run directory.

A stage runs once per model (dataset), reads the run directory through its
runtime context, exchanges paths with other stages as named artifacts, and by
default records its completion so that a rerun of the same run directory skips
it while its function, arguments and inputs are unchanged.
"""

from __future__ import annotations

import inspect
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, TypeVar

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.callable.callable_declarations import DatasetExecutionScope
from arraypipe.callable.catalog_declarations import FunctionCatalogModule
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


class TrainingStage(ABC):
    """A stage declared as a class: its artifacts compose over the MRO.

    A subclass declares the artifacts it adds in ``inputs`` and ``outputs``;
    the stage's full declaration is the ordered union over its MRO, so a
    capability mixin (one that consumes a router head, say) declares its
    artifact once and every stage inheriting it carries it. ``run`` is the
    stage's body: it receives the runtime context and one parameter per input
    and returns the outputs.

    Each concrete subclass derives one :func:`training_stage` step named after
    the class (``BuildCorpus`` -> ``build_corpus``); a module of stages adopts
    :class:`TrainingStageModule` so those steps import and catalog by name.
    """

    inputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    outputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    reuse: ClassVar[CompletionReuse] = ReuseRecordedCompletion()
    step: ClassVar[Callable]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.step = cls._derived_step()

    @abstractmethod
    def run(self, context, **inputs):
        """The stage's body: inputs in, outputs out."""

    @classmethod
    def declared(cls, attribute: str) -> tuple[str | ArtifactSpec, ...]:
        """The ordered union of ``attribute`` over the MRO, bases first."""
        return tuple(
            dict.fromkeys(
                declared
                for klass in reversed(cls.__mro__)
                for declared in vars(klass).get(attribute, ())
            )
        )

    @classmethod
    def step_name(cls) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def _derived_step(cls) -> Callable:
        stage = cls
        run_parameters = tuple(
            parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for parameter in tuple(inspect.signature(cls.run).parameters.values())[2:]
            if parameter.kind is not inspect.Parameter.VAR_KEYWORD
        )

        def step(*, artifact_batch: RuntimeArtifactBatch, context, **parameters):
            del artifact_batch
            return stage().run(context, **parameters)

        step.__name__ = step.__qualname__ = cls.step_name()
        step.__module__ = cls.__module__
        step.__doc__ = cls.__doc__
        step.__signature__ = inspect.Signature(
            (
                inspect.Parameter(
                    "artifact_batch",
                    inspect.Parameter.KEYWORD_ONLY,
                    annotation=RuntimeArtifactBatch,
                ),
                inspect.Parameter(STAGE_CONTEXT_PARAMETER, inspect.Parameter.KEYWORD_ONLY),
                *run_parameters,
            )
        )
        return training_stage(
            inputs=cls.declared("inputs"),
            outputs=cls.declared("outputs"),
            reuse=cls.reuse,
        )(step)


class TrainingStageModule(FunctionCatalogModule):
    """A module whose concrete training stages publish their steps by name."""

    def stages(self) -> tuple[type[TrainingStage], ...]:
        return tuple(
            value
            for value in vars(self).values()
            if isinstance(value, type)
            and issubclass(value, TrainingStage)
            and value.__module__ == self.__name__
            and not inspect.isabstract(value)
        )

    def catalog_functions(self) -> tuple[Callable, ...]:
        return tuple(stage.step for stage in self.stages())

    def __getattr__(self, name: str) -> Callable:
        for stage in self.stages():
            if stage.step_name() == name:
                return stage.step
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    @classmethod
    def adopt(cls, module_name: str) -> None:
        """Make the module ``module_name`` publish its stages' steps."""
        sys.modules[module_name].__class__ = cls
