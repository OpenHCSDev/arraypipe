"""Canonical OpenHCS import surface for arraybridge memory decorators.

The underlying memory conversion behavior belongs to arraybridge. OpenHCS adds
compiler/runtime metadata preservation at this boundary so memory declarations
and callable preparation contracts compose predictably.
"""
from __future__ import annotations


from collections.abc import Callable
import functools
import inspect
from typing import Any

import arraybridge as _arraybridge
from arraybridge import MemoryType
from arraypipe.array_callable.callable_decorators import attach_callable_contract_metadata
from arraypipe.array_callable.processing_contracts import (
    FlexibleContract,
    ProcessingContract,
)
from arraypipe.config.pipeline_config import runtime_config_parameter
from arraypipe.payload.runtime_array_values import is_array_payload
from arraypipe.payload.runtime_image_values import ImagePayload, PlainImagePayload
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from functools import wraps
from types import MappingProxyType
from typing import Mapping
from arraypipe.array_callable.callable_contract import (
    CallableProjection,
    _mutable_callable_namespace,
)
from arraypipe.callable.callable_request_binding import CallableRequestBinding
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute




@dataclass(frozen=True)
class RequestParameterName:
    """Validated implementation parameter name for callable request binding."""

    value: str

    def __post_init__(self) -> None:
        if not self.value:
            raise ValueError("request_parameter must be a non-empty string.")

@dataclass(frozen=True)
class RequestPublicFieldSelection:
    """Validated public request field selection."""

    request_type: type[object]
    field_names: tuple[str, ...] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        if self.field_names is None:
            return tuple(field.name for field in fields(self.request_type))
        return tuple(self.field_names)

def callable_request(
    request_type: type[object],
    *,
    request_parameter: str = "request",
    public_fields: tuple[str, ...] | None = None,
    public_defaults: Mapping[str, Any] | object = MappingProxyType({}),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Expose request-record fields as the public callable signature."""
    if not is_dataclass(request_type):
        raise TypeError(
            "callable_request request_type must be a dataclass type, "
            f"got {request_type!r}."
        )
    binding = CallableRequestBinding.from_dataclass(
        request_type=request_type,
        request_parameter=RequestParameterName(request_parameter).value,
        public_fields=RequestPublicFieldSelection(
            request_type=request_type,
            field_names=public_fields,
        ).names,
        public_defaults=_public_defaults_mapping(public_defaults),
    )

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        implementation_signature = inspect.signature(func)
        if request_parameter not in implementation_signature.parameters:
            raise ValueError(
                f"{func.__name__} must declare request parameter {request_parameter!r}."
            )
        public_signature = _request_public_signature(
            func,
            binding,
            implementation_signature,
        )

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = public_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return func(**binding.implementation_kwargs(bound.arguments))

        wrapper_namespace = _mutable_callable_namespace(wrapper)
        wrapper_namespace.pop(FunctionContractAttribute.canonical_signature, None)
        wrapper_namespace.pop(FunctionContractAttribute.raw_runtime_signature, None)
        wrapper_namespace[FunctionContractAttribute.callable_request_binding] = binding
        wrapper_namespace["__signature__"] = public_signature
        return wrapper

    return decorator

def _public_defaults_mapping(
    public_defaults: Mapping[str, Any] | object,
) -> Mapping[str, Any]:
    """Return request public defaults as a mapping."""
    if isinstance(public_defaults, Mapping):
        return public_defaults
    if is_dataclass(public_defaults) and not isinstance(public_defaults, type):
        return asdict(public_defaults)
    raise TypeError(
        "public_defaults must be a mapping or dataclass instance; "
        f"got {type(public_defaults).__name__}."
    )

def processing_prepare(*targets: Any) -> Any:
    """Declare a preparation callable for one or more processing callables.

    This keeps preparation binding explicit and colocated with the prepare
    function definition instead of relying on tail-end attribute assignment.
    """
    if not targets:
        raise ValueError("processing_prepare requires at least one target callable.")
    for target in targets:
        if not callable(target):
            raise TypeError(
                "processing_prepare targets must be callable, "
                f"got {type(target).__name__}."
            )

    def decorator(prepare: Any) -> Any:
        if not callable(prepare):
            raise TypeError(
                "processing_prepare can only decorate callables, "
                f"got {type(prepare).__name__}."
            )
        for target in targets:
            attach_processing_prepare(target, prepare)
        return prepare

    return decorator

def attach_processing_prepare(func: Any, prepare: Any) -> None:
    """Attach preparation metadata across a decorated callable family."""
    if not callable(func):
        raise TypeError(
            "attach_processing_prepare target must be callable, "
            f"got {type(func).__name__}."
        )
    if not callable(prepare):
        raise TypeError(
            "attach_processing_prepare prepare must be callable, "
            f"got {type(prepare).__name__}."
        )
    for target in CallableProjection.from_callable(func).prepare_targets():
        namespace = _mutable_callable_namespace(target)
        namespace.pop(FunctionContractAttribute.canonical_signature, None)
        namespace.pop(FunctionContractAttribute.raw_runtime_signature, None)
        namespace[FunctionContractAttribute.processing_prepare] = prepare

def _request_public_signature(
    func: Callable[..., Any],
    binding: CallableRequestBinding,
    implementation_signature: inspect.Signature,
) -> inspect.Signature:
    """Return the public signature with request fields expanded."""
    defaults = binding.public_defaults_dict
    annotations = binding.public_annotations_dict
    request_parameters = tuple(
        inspect.Parameter(
            field_name,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=_request_field_default(binding.request_type, field_name, defaults),
            annotation=annotations.get(field_name, inspect.Parameter.empty),
        )
        for field_name in binding.public_fields
    )
    local_parameters = tuple(
        parameter
        for name, parameter in implementation_signature.parameters.items()
        if name != binding.request_parameter
    )
    return inspect.Signature(
        parameters=(*request_parameters, *local_parameters),
        return_annotation=implementation_signature.return_annotation,
    )

def _request_field_default(
    request_type: type[object],
    field_name: str,
    public_defaults: Mapping[str, Any],
) -> Any:
    """Return the public default for one request field."""
    if field_name in public_defaults:
        return public_defaults[field_name]
    field_by_name = {field.name: field for field in fields(request_type)}
    field = field_by_name[field_name]
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:  # type: ignore[comparison-overlap]
        return field.default_factory()  # type: ignore[misc]
    return inspect.Parameter.empty

def _with_callable_metadata(decorator: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an arraybridge decorator with optional prepare and processing-contract metadata."""

    def memory_decorator(
        *args: Any,
        prepare: Any = None,
        contract: Any = None,
        **kwargs: Any,
    ) -> Any:
        if contract is None:
            contract = FlexibleContract
        processing_contract = (
            contract
            if isinstance(contract, type) and issubclass(contract, ProcessingContract)
            else None
        )
        if processing_contract is None:
            if not callable(contract):
                raise TypeError(
                    "Memory decorator contract must be a callable "
                    "arraybridge validator or a ProcessingContract class; got "
                    f"{contract!r}."
                )
            kwargs["contract"] = contract

        if args and callable(args[0]) and len(args) == 1:
            wrapped = decorator(image_payload_boundary(args[0]), **kwargs)
            _attach_callable_metadata(
                wrapped,
                prepare=prepare,
                processing_contract=processing_contract,
            )
            return wrapped

        arraybridge_decorator = decorator(*args, **kwargs)

        def decorate(target: Any) -> Any:
            wrapped = arraybridge_decorator(image_payload_boundary(target))
            _attach_callable_metadata(
                wrapped,
                prepare=prepare,
                processing_contract=processing_contract,
            )
            return wrapped

        return decorate

    memory_decorator.__name__ = getattr(decorator, "__name__", "memory_decorator")
    memory_decorator.__doc__ = getattr(decorator, "__doc__", None)
    memory_decorator.__module__ = __name__
    return memory_decorator


def _declares_image_payload(annotation: Any, *, member: type) -> bool:
    """Whether a parameter annotation admits payloads of family ``member``."""
    from python_introspect import is_union_type, resolve_annotated
    from typing import get_args

    annotation = resolve_annotated(annotation)
    if is_union_type(annotation):
        return any(
            _declares_image_payload(declared, member=member)
            for declared in get_args(annotation)
        )
    return isinstance(annotation, type) and issubclass(annotation, member)


def _admits_plain_image_payload(annotation: object) -> bool:
    """Whether a parameter annotation names ``ImagePayload`` itself."""
    from python_introspect import is_union_type, resolve_annotated
    from typing import get_args

    annotation = resolve_annotated(annotation)
    if is_union_type(annotation):
        return any(_admits_plain_image_payload(member) for member in get_args(annotation))
    return annotation is ImagePayload


@functools.cache
def image_payload_boundary(wrapped: Any) -> Any:
    """Wrap bare image arguments once where the callable declares ``ImagePayload``.

    This is where a processing function's image arguments turn from bare
    arrays into payloads: inside the memory decorator (so direct, runtime and
    slice-by-slice calls share it), and on composed raw leaves. The primary
    parameter is wrapped when it declares any payload family member; another
    parameter is wrapped when it declares ``ImagePayload`` itself and receives
    a bare array.
    """

    raw_signature = inspect.signature(inspect.unwrap(wrapped), eval_str=True)
    parameters = tuple(raw_signature.parameters.values())
    if not parameters:
        return wrapped
    primary = parameters[0].name
    image_parameters = tuple(
        (index, parameter.name)
        for index, parameter in enumerate(parameters)
        if (
            _declares_image_payload(parameter.annotation, member=ImagePayload)
            if index == 0
            else _admits_plain_image_payload(parameter.annotation)
        )
    )
    if not image_parameters:
        return wrapped
    positions = dict(image_parameters)

    def as_payload(name: str, value: object) -> Any:
        if name == primary:
            return ImagePayload.of(value)
        if is_array_payload(value) and not isinstance(value, ImagePayload):
            return PlainImagePayload(value)
        return value

    def as_bare(value: object) -> Any:
        if type(value) is PlainImagePayload:
            return value.data
        if type(value) is tuple:
            return tuple(as_bare(item) for item in value)
        return value

    @functools.wraps(wrapped)
    def image_payload_callable(*args: Any, **kwargs: Any) -> Any:
        primary_value: object = args[0] if args else kwargs.get(primary)
        args = tuple(
            as_payload(positions[index], value) if index in positions else value
            for index, value in enumerate(args)
        )
        for name in positions.values():
            if name in kwargs:
                kwargs[name] = as_payload(name, kwargs[name])
        result = wrapped(*args, **kwargs)
        # Bare pixels in, bare pixels out: a caller that passed an array (an
        # array library, slice-by-slice stacking) gets arrays back.
        if primary in positions.values() and not isinstance(primary_value, ImagePayload):
            return as_bare(result)
        return result

    return image_payload_callable


def _attach_callable_metadata(
    wrapped: Any,
    *,
    prepare: Any,
    processing_contract: Any,
) -> None:
    from python_introspect import add_parameter_exclusions, parameter_exclusions

    signature = _signature_with_resolved_raw_annotations(wrapped)
    raw_callable = inspect.unwrap(wrapped)
    add_parameter_exclusions(
        wrapped,
        parameter_exclusions(raw_callable),
    )
    normalized_parameter_items: list[inspect.Parameter] = []
    runtime_config_parameter_names: list[str] = []
    for parameter in signature.parameters.values():
        normalized = runtime_config_parameter(parameter)
        if normalized is not None:
            runtime_config_parameter_names.append(parameter.name)
            normalized = normalized.replace(default=normalized.annotation())
        normalized_parameter_items.append(
            parameter if normalized is None else normalized
        )
    normalized_parameters = tuple(normalized_parameter_items)
    if normalized_parameters != tuple(signature.parameters.values()):
        wrapped.__signature__ = signature.replace(parameters=normalized_parameters)
    if runtime_config_parameter_names:
        add_parameter_exclusions(wrapped, tuple(runtime_config_parameter_names))
    if prepare is not None:
        attach_processing_prepare(wrapped, prepare)
    if processing_contract is not None:
        _strip_unowned_semantic_controls(wrapped, processing_contract)
        attach_callable_contract_metadata(
            wrapped,
            processing_contract=processing_contract,
        )


def _signature_with_resolved_raw_annotations(wrapped: Any) -> inspect.Signature:
    """Resolve postponed annotations at their authoritative callable globals."""

    signature = inspect.signature(wrapped)
    raw_signature = inspect.signature(inspect.unwrap(wrapped), eval_str=True)
    raw_parameters = raw_signature.parameters
    parameters = tuple(
        (
            parameter.replace(annotation=raw_parameters[parameter.name].annotation)
            if parameter.name in raw_parameters
            else parameter
        )
        for parameter in signature.parameters.values()
    )
    return signature.replace(
        parameters=parameters,
        return_annotation=raw_signature.return_annotation,
    )


def _strip_unowned_semantic_controls(wrapped: Any, contract: Any) -> None:
    allowed_semantic_control_names = contract.injected_semantic_control_parameter_names()
    semantic_control_names = {
        parameter_type.require_parameter_name()
        for parameter_type in contract.semantic_control_parameter_types()
    }
    params_to_strip = semantic_control_names - allowed_semantic_control_names
    if not params_to_strip:
        return
    signature = inspect.signature(wrapped)
    enabled_hidden_defaults = tuple(
        name
        for name in params_to_strip
        if name in signature.parameters
        and signature.parameters[name].default is not inspect.Parameter.empty
        and bool(signature.parameters[name].default)
    )
    if enabled_hidden_defaults:
        raise ValueError(
            f"Processing contract {contract.key!r} cannot hide "
            "enabled semantic-control defaults: "
            f"{enabled_hidden_defaults!r}."
        )
    filtered_parameters = tuple(
        parameter
        for parameter in signature.parameters.values()
        if parameter.name not in params_to_strip
    )
    if len(filtered_parameters) != len(signature.parameters):
        wrapped.__signature__ = signature.replace(parameters=filtered_parameters)


memory_types = _with_callable_metadata(_arraybridge.memory_types)
for _memory_type in MemoryType:
    globals()[_memory_type.value] = _with_callable_metadata(
        getattr(_arraybridge, _memory_type.value)
    )

__all__ = [
    "memory_types",
    *(memory_type.value for memory_type in MemoryType),
]
