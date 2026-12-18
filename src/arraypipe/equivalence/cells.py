"""Scalar cell signatures for runtime equivalence."""

from __future__ import annotations

import hashlib
import math
import pickle
import re
from collections.abc import Mapping
from dataclasses import dataclass
from abc import abstractmethod
from typing import ClassVar
from arraypipe.registry import KeyedAutoRegistry
from functools import lru_cache

import numpy as np
from arraybridge import MemoryType, convert_memory, detect_memory_type
from arraybridge.devices import HOST
from arraypipe.equivalence.policy import RuntimeEquivalencePolicy


def array_memory_type(value: object) -> str | None:
    """Return the ArrayBridge memory type for an array payload, if known."""
    try:
        return detect_memory_type(value)
    except ValueError:
        return None


def canonical_numpy_array(value: object) -> np.ndarray | None:
    """Convert an ArrayBridge-supported array to canonical CPU NumPy."""
    source_type = array_memory_type(value)
    if source_type is None:
        return None
    array = (
        value
        if source_type == MemoryType.NUMPY.value
        else convert_memory(value, source_type, MemoryType.NUMPY.value, HOST)
    )
    return np.ascontiguousarray(array)


def canonical_scalar(value: object) -> object:
    """Return the Python scalar for backend scalar values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def semantic_array_payload(
    value: object,
) -> tuple[str, str, tuple[int, ...], str] | None:
    """Return a backend-independent exact payload for array content."""
    array = canonical_numpy_array(value)
    if array is None:
        return None
    digest = hashlib.sha256()
    digest.update(memoryview(array).cast("B"))
    return (
        "array",
        str(array.dtype),
        tuple(int(axis) for axis in array.shape),
        digest.hexdigest(),
    )


def semantic_array_shape(value: object) -> tuple[int, ...] | None:
    """Return backend-independent array shape without hashing content."""
    array = canonical_numpy_array(value)
    if array is None:
        return None
    return tuple(int(axis) for axis in array.shape)


_NAN_NAN_NAN_ROSTER: tuple[str, ...] = ('nan', '+nan', '-nan')


@dataclass(frozen=True, slots=True)
class RuntimeCellSignature(KeyedAutoRegistry, registry_key="wire_kind"):
    """One comparison cell; concrete members own missing and numeric semantics."""

    value: str
    wire_kind: ClassVar[str]

    @property
    def sort_key(self) -> tuple[str, str]:
        return (self.wire_kind, self.value)

    def to_cache_payload(self) -> tuple[str, str]:
        return (self.wire_kind, self.value)

    @classmethod
    def from_cache_payload(cls, payload: object) -> RuntimeCellSignature:
        match payload:
            case [str(kind), str(value)]:
                member = cls.named(kind)
                if member is None:
                    raise ValueError(f"Unknown runtime cell kind {kind!r}")
                return member(value)
            case _:
                raise ValueError("Runtime cell cache payload requires kind and value strings.")

    @abstractmethod
    def is_missing(self) -> bool:
        """Whether this comparison cell represents an absent measurement."""

    def numeric_value(self) -> float | None:
        return None

    def finite_numeric_value(self) -> float | None:
        return None

    def strict_finite_numeric_value(self) -> float | None:
        return None

    def is_nonfinite_number(self) -> bool:
        return False

    def supports_numeric_identity(self) -> bool:
        return False

    def text_value(self) -> str | None:
        return None


class EmptyCellSignature(RuntimeCellSignature):
    """Empty comparison cell."""

    __slots__ = ()
    wire_kind = "empty"

    def is_missing(self) -> bool:
        return True


class NumberCellSignature(RuntimeCellSignature):
    """Numeric comparison cell, retaining NaN, infinity and strict conversions."""

    __slots__ = ()
    wire_kind = "number"

    def is_missing(self) -> bool:
        try:
            return math.isnan(float(self.value))
        except ValueError:
            return False

    def numeric_value(self) -> float | None:
        value = float(self.value)
        return None if math.isnan(value) else value

    def strict_finite_numeric_value(self) -> float | None:
        value = float(self.value)
        return value if math.isfinite(value) else None

    def finite_numeric_value(self) -> float | None:
        try:
            return self.strict_finite_numeric_value()
        except ValueError:
            return None

    def is_nonfinite_number(self) -> bool:
        try:
            return not math.isfinite(float(self.value))
        except ValueError:
            return False

    def supports_numeric_identity(self) -> bool:
        return True


class TextCellSignature(RuntimeCellSignature):
    """Text comparison cell, including text that merely spells a numeric token."""

    __slots__ = ()
    wire_kind = "text"

    def is_missing(self) -> bool:
        return False

    def text_value(self) -> str:
        return self.value



def runtime_cell_signature(
    value: str,
    policy: RuntimeEquivalencePolicy,
) -> RuntimeCellSignature:
    """Return a canonical scalar signature for runtime table comparison."""
    text = value.strip()
    if not text:
        return EmptyCellSignature("")
    try:
        numeric = float(text)
    except ValueError:
        return TextCellSignature(text)
    return _runtime_numeric_cell_signature(numeric, policy.numeric_decimal_places)


def measurement_table_cell_payload(value: object) -> object:
    """Return a hashable exact payload for measurement-table cells."""
    value = canonical_scalar(value)
    if value is None:
        return None
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float) and math.isnan(value):
        return ("float", "nan")
    if isinstance(value, float):
        return ("float", repr(value))
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple(
                (
                    measurement_table_cell_payload(key),
                    measurement_table_cell_payload(nested_value),
                )
                for key, nested_value in value.items()
            ),
        )
    if isinstance(value, (tuple, list)):
        return (
            type(value).__name__,
            tuple(measurement_table_cell_payload(item) for item in value),
        )
    array_payload = semantic_array_payload(value)
    return (type(value).__name__, repr(value)) if array_payload is None else array_payload


@lru_cache(maxsize=256)
def _runtime_value_type_is_mapping(value_type: type[object]) -> bool:
    return issubclass(value_type, Mapping)


def runtime_value_is_mapping(value: object) -> bool:
    return _runtime_value_type_is_mapping(type(value))


_RUNTIME_NUMERIC_TEXT_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)$",
    re.IGNORECASE,
)


def runtime_numeric_text_value(text: str) -> float | None:
    stripped = text.strip()
    if not stripped or _RUNTIME_NUMERIC_TEXT_RE.fullmatch(stripped) is None:
        return None
    return float(stripped)


def measurement_numeric_runtime_value(
    value: object,
    policy: RuntimeEquivalencePolicy,
) -> float | None:
    numeric_value = runtime_numeric_text_value(str(value))
    if numeric_value is None:
        return None
    if math.isnan(numeric_value):
        return None
    if math.isfinite(numeric_value):
        return float(round(numeric_value, policy.numeric_decimal_places))
    return numeric_value


def _runtime_numeric_cell_signature(
    numeric: float,
    numeric_decimal_places: int,
) -> RuntimeCellSignature:
    if math.isnan(numeric):
        return NumberCellSignature("nan")
    if math.isinf(numeric):
        return NumberCellSignature("inf" if numeric > 0 else "-inf")
    rounded = round(numeric, numeric_decimal_places)
    return NumberCellSignature(repr(0.0 if rounded == 0 else rounded))


def runtime_measurement_cell_signature(
    value: object,
    policy: RuntimeEquivalencePolicy,
) -> RuntimeCellSignature:
    """Project one runtime measurement payload into a cell signature directly."""
    value = canonical_scalar(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        text = str(value).strip()
        numeric = runtime_numeric_text_value(text)
        if numeric is None:
            return (EmptyCellSignature(text) if not text else TextCellSignature(text))
        return _runtime_numeric_cell_signature(
            numeric,
            policy.numeric_decimal_places,
        )
    array_payload = semantic_array_payload(value)
    if array_payload is not None:
        dtype, shape, digest = array_payload[1:]
        return TextCellSignature(f"array:{dtype}:{'x'.join(str(axis) for axis in shape)}:{digest}")
    if runtime_value_is_mapping(value) or isinstance(value, (tuple, list)):
        value_digest = hashlib.blake2b(
            pickle.dumps(
                measurement_table_cell_payload(value),
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
            digest_size=32,
        )
        return TextCellSignature(f"{type(value).__name__}:{value_digest.hexdigest()}")
    return runtime_cell_signature(str(value), policy)


def runtime_measurement_cell_is_present(value: object) -> bool:
    """Return presence semantics for one runtime measurement cell payload."""
    value = canonical_scalar(value)
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        return bool(text) and text.lower() not in _NAN_NAN_NAN_ROSTER
    if isinstance(value, (bool, int)):
        return True
    if isinstance(value, float):
        return not math.isnan(value)
    array_shape = semantic_array_shape(value)
    if array_shape is not None:
        return any(axis > 0 for axis in array_shape)
    if runtime_value_is_mapping(value) or isinstance(value, (tuple, list)):
        return bool(value)
    text = str(value).strip()
    if not text:
        return False
    return text.lower() not in _NAN_NAN_NAN_ROSTER


def runtime_measurement_value_is_present(value: object) -> bool:
    """Return presence semantics for scalar or nested runtime measurement values."""
    if runtime_value_is_mapping(value):
        return any(
            runtime_measurement_value_is_present(nested) for nested in value.values()
        )
    return runtime_measurement_cell_is_present(value)


