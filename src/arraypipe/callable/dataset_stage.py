"""Domain-agnostic dataset-scoped DAG stages with MRO-composed artifact contracts.

A ``DatasetStage`` runs once per dataset workspace directory, reads the workspace
directory through its runtime ``context`` (``context.dataset_root``), exchanges
named artifacts with upstream and downstream stages, and records completions so
reruns skip unchanged work unless ``LiveDatasetStage`` opts into fresh execution.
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
from arraypipe.callable.function_contracts import (
    artifact_inputs,
    artifact_outputs,
    completion_reuse,
    execution_scope,
    normalize_input_artifact_spec,
    runtime_bound_parameters,
    runtime_context_parameter,
)
from arraypipe.context.runtime_values import ExecutionRuntimeParameter

_CallableT = TypeVar("_CallableT", bound=Callable[..., object])

STAGE_CONTEXT_PARAMETER = "context"
_DEFAULT_COMPLETION_REUSE = ReuseRecordedCompletion()


def dataset_stage(
    *,
    inputs: tuple[str | ArtifactSpec, ...] = (),
    outputs: tuple[str | ArtifactSpec, ...] = (),
    reuse: CompletionReuse = _DEFAULT_COMPLETION_REUSE,
    runtime_values: tuple[type[ExecutionRuntimeParameter], ...] = (),
) -> Callable[[_CallableT], _CallableT]:
    """Declare ``func`` as a dataset-scoped DAG stage."""
    declarations = (
        artifact_outputs(*outputs),
        artifact_inputs(*inputs),
        runtime_context_parameter(STAGE_CONTEXT_PARAMETER),
        runtime_bound_parameters(RuntimeArtifactBatch, *runtime_values),
        execution_scope(DatasetExecutionScope()),
        completion_reuse(reuse),
    )

    def decorator(func: _CallableT) -> _CallableT:
        for declare in declarations:
            func = declare(func)
        return func

    return decorator


class _DerivedStep:
    """Lazy class-bound descriptor caching ``Stage.step`` per concrete stage owner."""

    def __init__(self) -> None:
        self._steps: dict[type[DatasetStage], Callable[..., object]] = {}

    def __get__(
        self,
        instance: object,
        owner: type[DatasetStage],
    ) -> Callable[..., object]:
        del instance
        if owner not in self._steps:
            self._steps[owner] = owner._derived_step()
        return self._steps[owner]


def _input_parameter_name(spec: str | ArtifactSpec) -> str:
    normalized = normalize_input_artifact_spec(spec)
    return normalized.parameter_name or normalized.name


def _stage_ancestors(cls: type[DatasetStage]) -> tuple[type[DatasetStage], ...]:
    return tuple(
        klass
        for klass in reversed(cls.__mro__)
        if issubclass(klass, DatasetStage)
    )


class DatasetStage(ABC):
    """Class-declared dataset stage whose ``inputs`` and ``outputs`` compose over MRO."""

    inputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    outputs: ClassVar[tuple[str | ArtifactSpec, ...]] = ()
    runtime_values: ClassVar[tuple[type[ExecutionRuntimeParameter], ...]] = ()
    reuse: ClassVar[CompletionReuse] = ReuseRecordedCompletion()
    step = _DerivedStep()

    @abstractmethod
    def run(self, context, **inputs):
        """Execute this stage for ``context`` and declared ``inputs``."""

    @classmethod
    def step_inputs(cls) -> tuple[str | ArtifactSpec, ...]:
        return tuple(
            dict.fromkeys(
                declared
                for klass in _stage_ancestors(cls)
                for declared in klass.inputs
            )
        )

    @classmethod
    def step_outputs(cls) -> tuple[str | ArtifactSpec, ...]:
        return tuple(
            dict.fromkeys(
                declared
                for klass in _stage_ancestors(cls)
                for declared in klass.outputs
            )
        )

    @classmethod
    def step_runtime_values(cls) -> tuple[type[ExecutionRuntimeParameter], ...]:
        return tuple(
            dict.fromkeys(
                declared
                for klass in _stage_ancestors(cls)
                for declared in klass.runtime_values
            )
        )

    @classmethod
    def step_name(cls) -> str:
        return re.sub(r"(?<!^)(?<!_)(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def _derived_step(cls) -> Callable[..., object]:
        stage_cls = cls
        inputs = cls.step_inputs()
        outputs = cls.step_outputs()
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
                for name in dict.fromkeys(_input_parameter_name(spec) for spec in inputs)
                if name not in named and name not in runtime_value_names
            )

        def step(
            *,
            artifact_batch: RuntimeArtifactBatch,
            context: object,
            **parameters: object,
        ) -> object:
            del artifact_batch
            return stage_cls().run(context, **parameters)

        step.__name__ = step.__qualname__ = cls.step_name()
        step.__module__ = cls.__module__
        step.__doc__ = cls.__doc__
        runtime_parameters = tuple(rt.validated_parameter() for rt in runtime_values)
        vars(step)["__signature__"] = inspect.Signature(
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
        return dataset_stage(
            inputs=inputs,
            outputs=outputs,
            reuse=cls.reuse,
            runtime_values=runtime_values,
        )(step)


class LiveDatasetStage(DatasetStage):
    """Dataset stage opting into fresh execution on every run."""

    reuse: ClassVar[CompletionReuse] = RecomputeEveryRun()


class DatasetStageModule(FunctionCatalogModule):
    """Catalog module publishing concrete ``DatasetStage`` subclasses by ``step_name()``."""

    def stages(self) -> tuple[type[DatasetStage], ...]:
        return tuple(
            value
            for value in vars(self).values()
            if inspect.isclass(value)
            and issubclass(value, DatasetStage)
            and value.__module__ == self.__name__
            and not inspect.isabstract(value)
        )

    def catalog_functions(self) -> tuple[Callable[..., object], ...]:
        return tuple(stage.step for stage in self.stages())

    def __getattr__(self, name: str) -> Callable[..., object]:
        for stage in self.stages():
            if stage.step_name() == name:
                return stage.step
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    @classmethod
    def adopt(cls, module_name: str) -> None:
        """Bind ``module_name`` to ``DatasetStageModule`` so stages publish as module steps."""
        sys.modules[module_name].__class__ = cls


__all__ = [
    "STAGE_CONTEXT_PARAMETER",
    "DatasetStage",
    "DatasetStageModule",
    "LiveDatasetStage",
    "dataset_stage",
]
