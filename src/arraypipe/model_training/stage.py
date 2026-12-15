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
from arraypipe.callable.completion_reuse import (
    CompletionReuse,
    RecomputeEveryRun,
    ReuseRecordedCompletion,
)
from arraypipe.context.runtime_values import ExecutionRuntimeParameter
from arraypipe.array_pipeline.function_contracts import (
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
_DEFAULT_COMPLETION_REUSE = ReuseRecordedCompletion()


def training_stage(
    *,
    inputs: tuple[str | ArtifactSpec, ...] = (),
    outputs: tuple[str | ArtifactSpec, ...] = (),
    reuse: CompletionReuse = _DEFAULT_COMPLETION_REUSE,
    runtime_values: tuple[type[ExecutionRuntimeParameter], ...] = (),
) -> Callable[[F], F]:
    """Declare ``func`` as a training stage.

    ``inputs`` and ``outputs`` name the artifacts the stage reads from earlier
    stages and publishes to later ones; a parameter named after an input
    receives ``{model: (payload, ...)}``. ``reuse`` decides whether a recorded
    completion stands in for running the stage again. ``runtime_values`` names
    attached ``ExecutionRuntimeParameter`` types injected from ``ExecutingContext``.
    """

    declarations = (
        artifact_outputs(*outputs),
        artifact_inputs(*inputs),
        runtime_context_parameter(STAGE_CONTEXT_PARAMETER),
        runtime_bound_parameters(RuntimeArtifactBatch, *runtime_values),
        execution_scope(DatasetExecutionScope()),
        completion_reuse(reuse),
    )

    def decorator(func: F) -> F:
        for declare in declarations:
            func = declare(func)
        return func

    return decorator


class _DerivedStep:
    """``Stage.step``: each class's step, derived on first use and kept on that class.

    Deriving on first use (not at class creation) lets a family compute a
    stage's artifacts from the whole family, which exists only after every
    member is declared.
    """

    def __get__(self, instance: object, owner: type[TrainingStage]) -> Callable:
        derived = vars(owner).get("_derived_step_function")
        if derived is None:
            derived = owner._derived_step()
            owner._derived_step_function = derived
        return derived


class TrainingStage(ABC):
    """A stage declared as a class: its artifacts compose over the MRO.

    A subclass declares the artifacts it adds in ``inputs`` and ``outputs``;
    the stage's full declaration is the ordered union over its MRO, so a
    capability mixin (one that consumes a router head, say) declares its
    artifact once and every stage inheriting it carries it. ``run`` is the
    stage's body: it receives the runtime context and one parameter per input
    and returns the outputs. A ``run`` taking ``**inputs`` receives every
    declared input as a keyword.

    Each concrete subclass derives one :func:`training_stage` step named after
    the class (``BuildCorpus`` -> ``build_corpus``); a module of stages adopts
    :class:`TrainingStageModule` so those steps import and catalog by name. A
    family whose artifacts follow from the family itself (which stage feeds
    which) overrides :meth:`step_inputs` and :meth:`step_outputs`.
    """

    inputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    outputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    runtime_values: ClassVar[tuple[type[ExecutionRuntimeParameter], ...]] = ()
    reuse: ClassVar[CompletionReuse] = ReuseRecordedCompletion()
    step = _DerivedStep()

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
    def step_inputs(cls) -> tuple[str | ArtifactSpec, ...]:
        """The artifacts this stage consumes: by default ``inputs`` over the MRO."""
        return cls.declared("inputs")

    @classmethod
    def step_outputs(cls) -> tuple[str | ArtifactSpec, ...]:
        """The artifacts this stage produces: by default ``outputs`` over the MRO."""
        return cls.declared("outputs")

    @classmethod
    def step_runtime_values(cls) -> tuple[type[ExecutionRuntimeParameter], ...]:
        """Attached execution runtimes this stage requires: by default ``runtime_values`` over the MRO."""
        return cls.declared("runtime_values")

    @classmethod
    def step_name(cls) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def _derived_step(cls) -> Callable:
        stage = cls
        inputs, outputs = cls.step_inputs(), cls.step_outputs()
        runtime_values = cls.step_runtime_values()
        runtime_value_names = frozenset(
            rt.require_parameter_name() for rt in runtime_values
        )
        declared_parameters = tuple(inspect.signature(cls.run).parameters.values())[2:]
        run_parameters = tuple(
            parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for parameter in declared_parameters
            if parameter.kind is not inspect.Parameter.VAR_KEYWORD
            and parameter.name not in runtime_value_names
        )
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in declared_parameters):
            named = {parameter.name for parameter in run_parameters}
            run_parameters += tuple(
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
                for name in dict.fromkeys(_parameter_name(spec) for spec in inputs)
                if name not in named and name not in runtime_value_names
            )

        def step(*, artifact_batch: RuntimeArtifactBatch, context, **parameters):
            del artifact_batch
            return stage().run(context, **parameters)

        step.__name__ = step.__qualname__ = cls.step_name()
        step.__module__ = cls.__module__
        step.__doc__ = cls.__doc__
        runtime_parameters = tuple(rt.validated_parameter() for rt in runtime_values)
        step.__signature__ = inspect.Signature(
            (
                inspect.Parameter(
                    "artifact_batch",
                    inspect.Parameter.KEYWORD_ONLY,
                    annotation=RuntimeArtifactBatch,
                ),
                inspect.Parameter(STAGE_CONTEXT_PARAMETER, inspect.Parameter.KEYWORD_ONLY),
                *runtime_parameters,
                *run_parameters,
            )
        )
        step.__annotations__ = {
            "artifact_batch": RuntimeArtifactBatch,
            **{rt.require_parameter_name(): rt for rt in runtime_values},
        }
        return training_stage(
            inputs=inputs,
            outputs=outputs,
            reuse=cls.reuse,
            runtime_values=runtime_values,
        )(step)


class LiveTrainingStage(TrainingStage):
    """Declare fresh execution for live, process-local operations.

    The declared policy neither reads nor writes completion records. Explicit
    request-level completion overrides still select the execution policy.
    """

    reuse = RecomputeEveryRun()


def _parameter_name(spec: str | ArtifactSpec) -> str:
    """The keyword an input arrives under: its name, or its spec's parameter name."""
    if isinstance(spec, str):
        return spec
    return spec.parameter_name or spec.name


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
