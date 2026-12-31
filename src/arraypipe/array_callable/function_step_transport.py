"""Transport normalization for FunctionStep declarations."""

from __future__ import annotations

import logging

from dataclasses import dataclass, replace
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.compiled_function_pattern import CompiledFunctionPattern
from arraypipe.array_callable.function_pattern_normalization import NormalizedFunctionPattern
from arraypipe.array_callable.function_pattern_syntax import AuthoredFunctionPattern
from arraypipe.array_callable.function_reference import (
    FunctionReference,
    function_reference,
    with_raw_function_reference,
)
from arraypipe.array_callable.registry_service import RegistryService, get_function
from arraypipe.array_steps.function_step import FunctionStep

import arraypipe.array_callable.pycodify_formatters
from pycodify import SourceDocument
from python_introspect import Enableable



def approved_function_step_symbols() -> dict[str, Callable[..., object]]:
    """Return ``get_function`` plus registered catalog callables for static pipeline decoding."""
    approved: dict[str, Callable[..., object]] = {"get_function": get_function}
    for meta in RegistryService.get_all_functions_with_metadata().values():
        fn_name = getattr(meta.func, "__name__", "")
        if fn_name:
            approved[fn_name] = meta.func
    return approved


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineStepsDocument(SourceDocument):
    """The steps of one pipeline, saved as a Python file that assigns them."""

    pipeline_steps: list[FunctionStep]

    @classmethod
    def approved_source_symbols(cls) -> Mapping[str, Callable[..., object]]:
        return approved_function_step_symbols()


class FunctionStepTransportAuthority:
    """Canonicalize FunctionStep callables before process or ZMQ transport."""

    @classmethod
    def source_from_pipeline(
        cls,
        pipeline_steps: Sequence[FunctionStep],
        *,
        clean_mode: bool = True,
    ) -> str:
        """Normalize and pycodify one public FunctionStep list."""

        steps = list(pipeline_steps)
        cls._require_function_steps(steps)
        return PipelineStepsDocument(
            pipeline_steps=cls.normalize_pipeline(steps)
        ).to_source(
            header="# Edit this pipeline and save to apply changes",
            clean_mode=clean_mode,
        )

    @classmethod
    def pipeline_steps_from_namespace(
        cls,
        namespace: Mapping[str, object],
    ) -> list[FunctionStep]:
        """Require and normalize the public FunctionStep export."""
        return cls.normalized_steps(
            PipelineStepsDocument.from_namespace(namespace).pipeline_steps
        )

    @classmethod
    def normalized_steps(cls, pipeline_steps: object) -> list[FunctionStep]:
        """Require a list of FunctionStep and normalize each member."""
        if type(pipeline_steps) is not list:
            raise TypeError(
                "pipeline_steps must be a list[FunctionStep], "
                f"got {type(pipeline_steps).__name__}."
            )
        cls._require_function_steps(pipeline_steps)
        return cls.normalize_pipeline(pipeline_steps)

    @classmethod
    def _require_function_steps(cls, pipeline_steps: Sequence[object]) -> None:
        for index, step in enumerate(pipeline_steps):
            if not isinstance(step, FunctionStep):
                raise TypeError(
                    f"Pipeline member {index} must be FunctionStep, "
                    f"got {type(step).__name__}."
                )

    @classmethod
    def normalize_pipeline(cls, definition_pipeline: list[Any]) -> list[Any]:
        normalized = [cls.normalize_step(step) for step in definition_pipeline]
        return normalized

    @classmethod
    def normalize_contexts(cls, contexts: Mapping[str, Any]) -> dict[str, Any]:
        # Preserve declaration aliases across axis-specific executable bindings.
        # The identity table lives only for this normalization.
        contracts: dict[int, CallableContract] = {}
        return {
            axis_id: cls.normalize_context(context, contracts=contracts)
            for axis_id, context in contexts.items()
        }

    @classmethod
    def normalize_context(
        cls,
        context: Any,
        *,
        contracts: dict[int, CallableContract] | None = None,
    ) -> Any:
        """Derive transport plans without replacing prepared runtime contracts."""
        if contracts is None:
            contracts = {}
        normalized_step_plans = {}
        for step_id, step_plan in context.step_plans.items():
            compiled_pattern = step_plan.compiled_function_pattern
            normalized_step_plans[step_id] = (
                step_plan
                if compiled_pattern is None
                else replace(
                    step_plan,
                    compiled_function_pattern=cls.normalize_compiled_pattern(
                        compiled_pattern,
                        contracts=contracts,
                    ),
                )
            )
        return context.with_step_plans(normalized_step_plans)

    @classmethod
    def normalize_step(cls, step: Any) -> Any:
        return step.map_function_spec(cls.normalize_function_spec)

    @classmethod
    def normalize_function_spec(cls, func_spec: Any) -> Any:
        def _normalize_pattern(pattern: NormalizedFunctionPattern) -> NormalizedFunctionPattern:
            contracts: dict[int, CallableContract] = {}
            return replace(
                pattern,
                groups=tuple(
                    replace(
                        group,
                        items=tuple(
                            cls.normalize_compiled_invocation(item, contracts=contracts)
                            for item in group.items
                        ),
                    )
                    for group in pattern.groups
                ),
            )

        return NormalizedFunctionPattern.map_or_authored(
            func_spec,
            on_normalized=_normalize_pattern,
            on_authored=lambda raw_spec: AuthoredFunctionPattern.map_leaves(
                raw_spec, cls._normalize_leaf
            ),
        )

    @classmethod
    def _normalize_leaf(cls, leaf: Any, func: Any, kwargs: Any) -> Any:
        normalized = cls.normalize_callable(func)
        if normalized is func:
            return leaf
        return normalized if kwargs is None else (normalized, kwargs)

    @classmethod
    def normalize_callable(cls, func: Any) -> Any:
        return FunctionReference.normalize_callable_or_reference(
            func,
            normalize_reference=cls.normalize_function_reference,
            normalize_plain=lambda target: RegistryService.for_callable(
                target
            ).registered_callable(),
        )

    @classmethod
    def normalize_function_reference(
        cls,
        reference: FunctionReference,
    ) -> FunctionReference:
        declaration = with_raw_function_reference(
            reference.declaration
        )
        if declaration is reference.declaration:
            return reference
        return replace(reference, declaration=declaration)

    @classmethod
    def normalize_compiled_pattern(
        cls,
        pattern: CompiledFunctionPattern,
        *,
        contracts: dict[int, CallableContract] | None = None,
    ) -> CompiledFunctionPattern:
        if contracts is None:
            contracts = {}
        groups = tuple(
            cls.normalize_compiled_group(group, contracts=contracts)
            for group in pattern.groups
        )
        if all(
            normalized is original
            for normalized, original in zip(groups, pattern.groups)
        ):
            return pattern
        return replace(pattern, groups=groups)

    @classmethod
    def normalize_compiled_group(
        cls,
        group: CompiledFunctionGroup,
        *,
        contracts: dict[int, CallableContract] | None = None,
    ) -> CompiledFunctionGroup:
        if contracts is None:
            contracts = {}
        invocations = tuple(
            cls.normalize_compiled_invocation(invocation, contracts=contracts)
            for invocation in group.invocations
        )
        if all(
            normalized is original
            for normalized, original in zip(invocations, group.invocations)
        ):
            return group
        return replace(group, invocations=invocations)

    @classmethod
    def normalize_compiled_invocation(
        cls,
        invocation: NormalizedFunctionItem,
        *,
        contracts: dict[int, CallableContract] | None = None,
    ) -> NormalizedFunctionItem:
        contract = cls.normalize_callable_contract(
            invocation.contract, contracts=contracts,
        )
        if contract is invocation.contract:
            return invocation
        return replace(invocation, contract=contract)

    @classmethod
    def normalize_callable_contract(
        cls,
        contract: CallableContract,
        *,
        contracts: dict[int, CallableContract] | None = None,
    ) -> CallableContract:
        if contracts is not None and id(contract) in contracts:
            return contracts[id(contract)]
        normalized_func = cls.normalize_callable(contract.func)
        normalized = with_raw_function_reference(
            contract
        )
        if normalized_func is not contract.func:
            normalized = replace(normalized, func=normalized_func)
        if contracts is not None:
            contracts[id(contract)] = normalized
        return normalized


logger = logging.getLogger(__name__)


def reference_pipeline_in_place(pipeline_definition: list[AbstractStep]) -> None:
    """Mutate FunctionStep callables into FunctionReferences for compilation."""
    logger.debug("FUNCTION REFRESH: Processing %s steps", len(pipeline_definition))
    for step_idx, step in enumerate(pipeline_definition):
        step.map_function_spec_in_place(
            _reference_function_spec,
            step_idx=step_idx,
            step_logger=logger,
        )


def _reference_function_spec(func_value: object) -> object:
    if isinstance(func_value, NormalizedFunctionPattern):
        return func_value

    def reference_leaf(leaf, func, params):
        func_ref = function_reference(func) if callable(func) else func
        if params is None:
            return func_ref
        if Enableable.disabled_in(params):
            return None
        if Enableable.parameter_in(params):
            params = Enableable.without_parameter(params)
        return (func_ref, params)

    return AuthoredFunctionPattern.map_leaves(func_value, reference_leaf)
