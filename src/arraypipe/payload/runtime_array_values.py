"""Nominal runtime array payload protocol and NumPy interoperation."""

from __future__ import annotations

from arraypipe.util.debug_protocols import DebugShapeProvider, DebugValueFactProvider
from arraypipe.artifacts.payloads import PayloadShape

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Self

import numpy as np
from arraybridge import ArrayGeometry, ArrayPayload, detect_memory_type
from arraypipe.registry import KeyedAutoRegistry


class _UfuncMethodInvoker(KeyedAutoRegistry, registry_key="method_name"):
    """Nominal NumPy ``__array_ufunc__`` protocol method dispatcher."""

    __registry__: ClassVar[dict[str, type[_UfuncMethodInvoker]]] = {}
    method_name: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def invoke(
        cls,
        ufunc: Any,
        inputs: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any: ...


class _UfuncCallInvoker(_UfuncMethodInvoker):
    method_name = "__call__"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc(*inputs, **kwargs)


class _UfuncReduceInvoker(_UfuncMethodInvoker):
    method_name = "reduce"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc.reduce(*inputs, **kwargs)


class _UfuncAccumulateInvoker(_UfuncMethodInvoker):
    method_name = "accumulate"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc.accumulate(*inputs, **kwargs)


class _UfuncReduceatInvoker(_UfuncMethodInvoker):
    method_name = "reduceat"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc.reduceat(*inputs, **kwargs)


class _UfuncOuterInvoker(_UfuncMethodInvoker):
    method_name = "outer"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc.outer(*inputs, **kwargs)


class _UfuncAtInvoker(_UfuncMethodInvoker):
    method_name = "at"

    @classmethod
    def invoke(cls, ufunc: Any, inputs: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        return ufunc.at(*inputs, **kwargs)


def runtime_array_ufunc_result(
    ufunc: Any,
    method: str,
    inputs: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    """Invoke a NumPy ``__array_ufunc__`` protocol method without dynamic lookup."""
    invoker = _UfuncMethodInvoker.__registry__.get(method)
    if invoker is None:
        return NotImplemented
    return invoker.invoke(ufunc, inputs, kwargs)


class RuntimeArrayPayload(ArrayPayload, DebugShapeProvider, ABC):
    """Nominal ABC for array payload types accepted by runtime artifacts."""

    __array_priority__ = 1000

    @property
    @abstractmethod
    def shape(self) -> Any: ...

    @property
    def dtype(self) -> Any:
        """Return the array dtype; structured owners may derive it before realization."""
        return self.array_payload_data().dtype

    @property
    def geometry(self) -> ArrayGeometry:
        """Return the array geometry; structured owners derive it without realizing."""
        return ArrayGeometry(tuple(int(size) for size in self.shape))

    @abstractmethod
    def array_payload_data(self) -> Any: ...

    @abstractmethod
    def with_data(self, data: Any) -> Self: ...

    def array_ufunc_result(self, result: Any) -> Any:
        if isinstance(result, tuple):
            return tuple(self.array_ufunc_result(item) for item in result)
        if isinstance(result, np.ndarray) and np.issubdtype(result.dtype, np.bool_):
            return result
        if isinstance(result, np.ndarray):
            return self.with_data(result)
        return result

    def debug_array_facts(self) -> tuple[list[str], str | None]:
        facts = [f"shape={self.shape!r}"]
        dtype: str | None = None
        payload_data = self.array_payload_data()
        if isinstance(payload_data, np.ndarray):
            dtype = str(payload_data.dtype)
            facts.append(f"dtype={dtype!r}")
        return facts, dtype

    def debug_shape(self) -> tuple[tuple[int, ...] | None, str | None]:
        shape = tuple(int(axis_size) for axis_size in self.shape)
        payload_data = self.array_payload_data()
        dtype = str(payload_data.dtype) if isinstance(payload_data, np.ndarray) else None
        return shape, dtype

    def compare_array_payload(self, other: Any, ufunc: Any) -> Any:
        return ufunc(np.asarray(self), runtime_array_operand(other))

    def __lt__(self, other: Any) -> Any:
        return self.compare_array_payload(other, np.less)

    def __le__(self, other: Any) -> Any:
        return self.compare_array_payload(other, np.less_equal)

    def __gt__(self, other: Any) -> Any:
        return self.compare_array_payload(other, np.greater)

    def __ge__(self, other: Any) -> Any:
        return self.compare_array_payload(other, np.greater_equal)

    def __array_ufunc__(
        self,
        ufunc: Any,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        converted_inputs = tuple(runtime_array_operand(value) for value in inputs)
        if "out" in kwargs:
            kwargs = {
                **kwargs,
                "out": tuple(runtime_array_operand(value) for value in kwargs["out"]),
            }
        result = runtime_array_ufunc_result(ufunc, method, converted_inputs, kwargs)
        if result is NotImplemented:
            return NotImplemented
        return self.array_ufunc_result(result)

    def profile_payload_shape(self):
        """Return cheap shape tuple used by payload profiling."""
        return tuple(self.shape)

    def profile_payload_fields(self, prefix: str) -> dict[str, Any]:
        """Return cheap payload shape/size fields without materializing elements."""
        shape = self.profile_payload_shape()
        return {
            f"{prefix}_type": type(self).__name__,
            f"{prefix}_shape": shape,
            f"{prefix}_nbytes": (
                None
                if shape is None
                else int(np.prod(shape)) * np.dtype(self.dtype).itemsize
            ),
        }


class DataBackedRuntimeArrayPayload(RuntimeArrayPayload):
    """Runtime array payload whose concrete array is stored in ``data``."""

    data: Any

    @property
    def shape(self) -> Any:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> Any:
        return self.data.dtype

    def __array__(self, dtype: Any | None = None) -> Any:
        import numpy as np

        return np.asarray(self.data, dtype=dtype)

    def array_payload_data(self) -> Any:
        return self.data

    def __getitem__(self, key: Any) -> Any:
        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)


RuntimeArrayData = RuntimeArrayPayload | np.ndarray


def runtime_array_operand(value: object) -> Any:
    """Return the ndarray operand for nominal runtime array payloads."""
    if isinstance(value, RuntimeArrayPayload):
        return value.array_payload_data()
    return value


def array_geometry(value: object) -> ArrayGeometry:
    """Return the geometry of an array or runtime payload without realizing it."""
    if isinstance(value, RuntimeArrayPayload):
        return value.geometry
    return ArrayGeometry.require_from_value(value)


def mask_array(mask: Any) -> Any:
    """Return the concrete array of a mask given as an array or array payload."""
    operand = runtime_array_operand(mask)
    return operand if is_array_payload(operand) else np.asarray(operand)


def is_array_payload(data: object) -> bool:
    """Return whether ArrayPipe or ArrayBridge owns this array payload type."""
    if isinstance(data, RuntimeArrayPayload):
        return True
    try:
        detect_memory_type(data)
    except ValueError:
        return False
    return True


class ArrayPayloadShape(PayloadShape):
    name = "array"

    @classmethod
    def accepts(cls, value: object) -> bool:
        return is_array_payload(value)


def _ndarray_debug_value_facts(value: object) -> list[str] | None:
    if not isinstance(value, np.ndarray):
        return None
    return [f"shape={value.shape!r}", f"dtype={str(value.dtype)!r}"]


def _ndarray_debug_shape(
    value: object,
) -> tuple[tuple[int, ...] | None, str | None] | None:
    if not isinstance(value, np.ndarray):
        return None
    return tuple(int(axis_size) for axis_size in value.shape), str(value.dtype)


DebugValueFactProvider.register_external_value_facts_provider(_ndarray_debug_value_facts)
DebugShapeProvider.register_external_shape_provider(_ndarray_debug_shape)
