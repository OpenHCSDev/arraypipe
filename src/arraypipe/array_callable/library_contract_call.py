from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from arraybridge import MemoryContractAttribute
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.callable_declaration_values import (
    POSITIONAL_PARAMETER_KINDS,
    CallableDeclaration,
)
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.array_callable.object_label_execution_modes import ObjectLabelInputExecutionMode
from arraypipe.array_callable.processing_contracts import (
    ContractCall,
    PlaneSplit,
    Pure2DSliceResultBatch,
    contextualize_main_image_output,
)
from arraypipe.array_callable.pure2d_strategies import (
    Pure2DAuxiliaryOutputAggregator,
    Pure2DInputSlicer,
)
from arraypipe.callable.runtime_batch_executors import runtime_batch_executors_from_callable
from arraypipe.payload.runtime_plane_projection import RuntimePlaneAxisValueProjection
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from abc import ABC, abstractmethod
from dataclasses import dataclass, field



class CallableContractContractCall(ContractCall):
    """Shared callable_contract override beneath ContractCall."""

    @property
    def callable_contract(self) -> CallableContract:
        return self._callable_contract


class LibraryContractCall(CallableContractContractCall):
    """Registry wrappers: the callable's own contract binds its main flow."""

    def __init__(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        image: Any,
    ) -> None:

        self.func = func
        self.args = tuple(args)
        self.image = image
        self._callable_contract = CallableContract.from_callable(func)

    @property
    def parameters(self) -> Mapping[str, inspect.Parameter]:

        return CallableDeclaration.callable_signature(self.func).parameters

    @property
    def batch_executors(self) -> Mapping[Any, Callable[..., Any]]:
        return runtime_batch_executors_from_callable(self.func)

    def invoke(
        self,
        value: Any,
        kwargs: Mapping[str, Any],
        *,
        func: Callable[..., Any] | None = None,
    ) -> Any:
        return RuntimeCallablePolicy().invocation(
            self.func if func is None else func,
            (self.callable_contract.runtime_main_flow_call_argument(value), *self.args),
            kwargs,
        ).call()

    def invoke_unbound(self, value: Any, kwargs: Mapping[str, Any]) -> Any:
        return RuntimeCallablePolicy().invocation(
            self.func, (value, *self.args), kwargs,
        ).call()

    def whole_output(self, result: Any) -> Any:
        return contextualize_main_image_output(self.image, result)

    def _positional_parameters(self) -> tuple[inspect.Parameter, ...]:
        return tuple(
            parameter
            for parameter in tuple(inspect.signature(self.func).parameters.values())[1:]
            if parameter.kind in POSITIONAL_PARAMETER_KINDS
        )

    def _consumes_full_label_stack(self, kwargs: Mapping[str, Any]) -> bool:
        """Whether the callable measures labels over their whole stack."""

        try:
            namespace = vars(self.func)
        except TypeError:
            return False
        declared = namespace.get(FunctionContractAttribute.object_label_input_execution_mode)
        if not (isinstance(declared, type) and issubclass(declared, ObjectLabelInputExecutionMode)):
            return False
        if not declared.preserves_full_stack(image_stack_required=False):
            return False
        positional = (
            dict(zip((p.name for p in self._positional_parameters()), self.args))
            if self.args else {}
        )
        return {**positional, **kwargs}.get("labels") is not None

    def plane_split(self, kwargs: Mapping[str, Any]) -> PlaneSplit | None:
        image = self.image
        output_memory_type = MemoryContractAttribute.OUTPUT.read(self.func)
        input_memory_type = MemoryContractAttribute.INPUT.read(
            self.func,
            output_memory_type,
        )
        slicer = Pure2DInputSlicer.strategy_for_value(image)
        if self._consumes_full_label_stack(kwargs):
            return None
        if slicer.is_single_plane_value():
            return None
        input_metadata = image.metadata
        plane_axis = input_metadata.plane_axis
        plane_axis.require_leading_data(
            "PURE_2D multi-plane execution requires the input payload to "
            "declare its runtime plane axis."
        )
        kwargs = dict(kwargs)
        if self.args:
            positional_parameters = self._positional_parameters()
            if len(self.args) > len(positional_parameters):
                raise TypeError(
                    f"{self.func.__name__} expected at "
                    f"most {len(positional_parameters)} positional argument(s) after "
                    f"image, got {len(self.args)}."
                )
            for parameter, value in zip(positional_parameters, self.args):
                kwargs.setdefault(parameter.name, value)
            self.args = self.args[len(positional_parameters):]
        return PlaneSplit(
            slices=tuple(slicer.slice_value(input_memory_type)),
            plane_axis=plane_axis,
            memory_type=output_memory_type,
            kwargs=kwargs,
            source_aliases=input_metadata.source_image_names,
        )

    def unsplit(self, kwargs: Mapping[str, Any]) -> Any:
        if self._consumes_full_label_stack(kwargs):
            return self.invoke_unbound(self.image, kwargs)
        return super().unsplit(kwargs)

    def slice_kwargs(
        self,
        split: PlaneSplit,
        kwargs: Mapping[str, Any],
        slice_index: int,
        slice_count: int,
    ) -> Mapping[str, Any]:
        return RuntimeSliceProjection.kwargs_for_slice(
            kwargs,
            RuntimePlaneAxisValueProjection.from_selected_plane(
                axis=split.plane_axis,
                source_aliases=split.source_aliases,
                plane_index=slice_index,
                axis_size=slice_count,
            ),
        )

    def aggregate_slices(
        self, split: PlaneSplit, batch: Pure2DSliceResultBatch,
    ) -> Any:
        stacked_main_output = Pure2DAuxiliaryOutputAggregator.aggregate(
            batch.main_outputs,
            split.memory_type,
            plane_axis=split.plane_axis,
        )
        if not batch.auxiliary_groups:
            return stacked_main_output
        return (
            stacked_main_output,
            *(
                Pure2DAuxiliaryOutputAggregator.aggregate(
                    values,
                    split.memory_type,
                    plane_axis=split.plane_axis,
                )
                for values in batch.auxiliary_groups
            ),
        )


class RuntimeCallableView(ABC):
    """Which callable object a runtime invocation calls."""

    @classmethod
    @abstractmethod
    def resolve(cls, func: Callable[..., Any]) -> Callable[..., Any]:
        """Return the callable object selected by this view."""


class DecoratedCallableView(RuntimeCallableView):
    """Call the decorated callable as given."""

    @classmethod
    def resolve(cls, func: Callable[..., Any]) -> Callable[..., Any]:
        return func


class RawCallableView(RuntimeCallableView):
    """Call the raw runtime callable behind the decorated one."""

    @classmethod
    def resolve(cls, func: Callable[..., Any]) -> Callable[..., Any]:

        return CallableContract.from_callable(func).resolve_raw_runtime_callable()


class RuntimeInvocationKwargPolicy(ABC):
    """Which keyword arguments a runtime invocation passes."""

    @classmethod
    @abstractmethod
    def accepted_kwargs(
        cls,
        func: Callable[..., Any],
        kwargs: Mapping[str, Any],
        *,
        signature: inspect.Signature | None = None,
    ) -> dict[str, Any]:
        """Return kwargs accepted by ``func`` under this policy."""


class PassThroughKwargs(RuntimeInvocationKwargPolicy):
    """Pass every keyword argument."""

    @classmethod
    def accepted_kwargs(
        cls,
        func: Callable[..., Any],
        kwargs: Mapping[str, Any],
        *,
        signature: inspect.Signature | None = None,
    ) -> dict[str, Any]:
        del func, signature
        return dict(kwargs)


class SignatureFilteredKwargs(RuntimeInvocationKwargPolicy):
    """Pass only the keyword arguments the callable's signature declares."""

    @classmethod
    def accepted_kwargs(
        cls,
        func: Callable[..., Any],
        kwargs: Mapping[str, Any],
        *,
        signature: inspect.Signature | None = None,
    ) -> dict[str, Any]:

        parameters = (
            CallableDeclaration.callable_signature(func) if signature is None else signature
        ).parameters
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return dict(kwargs)
        return {name: value for name, value in kwargs.items() if name in parameters}


@dataclass(frozen=True, kw_only=True)
class RuntimeCallablePolicy:
    """Reusable runtime callable invocation semantics."""

    callable_view: type[RuntimeCallableView] = DecoratedCallableView
    kwarg_policy: type[RuntimeInvocationKwargPolicy] = PassThroughKwargs

    def contract_invocation(
        self,
        contract: CallableContract,
        func: Callable[..., Any],
        image: Any,
        kwargs: Mapping[str, Any],
    ) -> RuntimeCallableInvocation:
        """Bind the prepared main-image carrier and actual raw execution ABI."""
        return self.invocation(
            func,
            (contract.raw_main_flow_call_argument(image),),
            kwargs,
            signature=contract.raw_runtime_signature,
        )

    def invocation(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        *,
        signature: inspect.Signature | None = None,
    ) -> RuntimeCallableInvocation:
        return RuntimeCallableInvocation(
            func=func,
            args=args,
            kwargs=kwargs,
            callable_view=self.callable_view,
            kwarg_policy=self.kwarg_policy,
            signature=signature,
        )


@dataclass(frozen=True)
class RuntimeCallableInvocation(RuntimeCallablePolicy):
    """Typed runtime invocation boundary for processing-contract callables."""

    func: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    signature: inspect.Signature | None = None

    def call(self) -> Any:
        target = self.callable_view.resolve(self.func)
        return target(
            *self.args,
            **self.kwarg_policy.accepted_kwargs(
                target, self.kwargs, signature=self.signature
            ),
        )
