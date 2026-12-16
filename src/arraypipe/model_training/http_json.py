"""Canonical stdlib HTTP byte and JSON request helpers.

Single transport owner for `urllib.request` JSON/byte calls across `serving/`,
`eval/`, `data/`, `practice/`, and `train_offbox/`. Always closes response
handles via a context manager and fails loud when a JSON object is required.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import cast
import urllib.request


from collections.abc import Sequence, Sized
from dataclasses import MISSING, Field
from functools import singledispatch
import math
from pathlib import Path
import sys
from typing import Protocol, TypeGuard, TypeVar


if sys.version_info >= (3, 13):
    from typing import TypeIs
else:
    from typing_extensions import TypeIs

_T = TypeVar("_T")

_T_co = TypeVar("_T_co", covariant=True)

_MISSING_TYPE = type(MISSING)

class ForeignPredicate(Protocol[_T_co]):
    """Exact or exclusion-filtered predicate that statically narrows `object` to `T`."""

    def __call__(self, value: object, /) -> TypeGuard[_T_co]: ...

class ForeignTypeIs(Protocol[_T]):
    """Subclass-aware predicate (`isinstance`-equivalent) that intersects/narrows `object` with `T`."""

    def __call__(self, value: object, /) -> TypeIs[_T]: ...

def _return_true(_value: object) -> bool:
    return True

def _return_false(_value: object) -> bool:
    return False

_COMMON_BUILTINS: tuple[type, ...] = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    bytearray,
    dict,
    list,
    tuple,
    set,
    frozenset,
)

def foreign_instance_check(
    *types: type,
    exclude: tuple[type, ...] = (),
) -> ForeignPredicate[_T]:
    """Return a singledispatch predicate matching instances of `types` except `exclude`."""

    @singledispatch
    def _matches(_value: object) -> bool:
        return False

    for target in types:
        _matches.register(target, _return_true)
    for excluded in exclude:
        _matches.register(excluded, _return_false)

    # Precompute immutable exact-type answers for common builtins and declared target/exclude
    # classes so hot-path JSON/wire checks resolve via one C dict lookup instead of WeakKeyDictionary
    # singledispatch overhead, while subclasses and ABC virtuals still fall through to `_matches`.
    exact_map: dict[type, bool] = {
        cls: _matches.dispatch(cls) is _return_true
        for cls in (*_COMMON_BUILTINS, *types, *exclude)
    }

    def _fast_matches(value: object) -> bool:
        cached = exact_map.get(type(value))
        if cached is not None:
            return cached
        return _matches(value)

    return cast(ForeignPredicate[_T], _fast_matches)

def foreign_exact_check(*types: type) -> ForeignPredicate[_T]:
    """Return a predicate matching objects whose exact runtime class is in `types`."""
    allowed = frozenset(types)

    def _matches(value: object) -> bool:
        return type(value) in allowed

    return cast(ForeignPredicate[_T], _matches)

def foreign_subclass_check(*bases: type) -> ForeignPredicate[type]:
    """Return a singledispatch predicate matching classes whose MRO contains any of `bases`."""
    targets = frozenset(bases)

    @singledispatch
    def _matches(_value: object) -> bool:
        return False

    @_matches.register(type)
    def _matches_type(cls: type) -> bool:
        return any(base in cls.__mro__ for base in targets)

    return cast(ForeignPredicate[type], _matches)

is_dict: ForeignTypeIs[dict] = cast(ForeignTypeIs[dict], foreign_instance_check(dict))

is_str: ForeignTypeIs[str] = cast(ForeignTypeIs[str], foreign_instance_check(str))

is_list: ForeignTypeIs[list] = cast(ForeignTypeIs[list], foreign_instance_check(list))

is_int: ForeignTypeIs[int] = cast(ForeignTypeIs[int], foreign_instance_check(int))

is_strict_int: ForeignPredicate[int] = foreign_instance_check(int, exclude=(bool,))

is_bool: ForeignTypeIs[bool] = cast(ForeignTypeIs[bool], foreign_instance_check(bool))

is_float: ForeignTypeIs[float] = cast(ForeignTypeIs[float], foreign_instance_check(float))

is_number: ForeignTypeIs[int | float] = cast(ForeignTypeIs[int | float], foreign_instance_check(int, float))

is_strict_number: ForeignPredicate[int | float] = foreign_instance_check(int, float, exclude=(bool,))

is_tuple: ForeignTypeIs[tuple] = cast(ForeignTypeIs[tuple], foreign_instance_check(tuple))

is_list_or_tuple: ForeignTypeIs[list | tuple] = cast(
    ForeignTypeIs[list | tuple], foreign_instance_check(list, tuple)
)

is_str_or_bytes: ForeignTypeIs[str | bytes] = cast(
    ForeignTypeIs[str | bytes], foreign_instance_check(str, bytes)
)

is_str_or_bytes_like: ForeignTypeIs[str | bytes | bytearray] = cast(
    ForeignTypeIs[str | bytes | bytearray], foreign_instance_check(str, bytes, bytearray)
)

is_bytes: ForeignTypeIs[bytes] = cast(ForeignTypeIs[bytes], foreign_instance_check(bytes))

is_bytes_like: ForeignTypeIs[bytes | bytearray] = cast(
    ForeignTypeIs[bytes | bytearray], foreign_instance_check(bytes, bytearray)
)

is_set: ForeignTypeIs[set] = cast(ForeignTypeIs[set], foreign_instance_check(set))

is_frozenset: ForeignTypeIs[frozenset] = cast(ForeignTypeIs[frozenset], foreign_instance_check(frozenset))

is_type: ForeignTypeIs[type] = cast(ForeignTypeIs[type], foreign_instance_check(type))

is_slice: ForeignTypeIs[slice] = cast(ForeignTypeIs[slice], foreign_instance_check(slice))

is_exception: ForeignTypeIs[Exception] = cast(ForeignTypeIs[Exception], foreign_instance_check(Exception))

is_runtime_error: ForeignTypeIs[RuntimeError] = cast(
    ForeignTypeIs[RuntimeError], foreign_instance_check(RuntimeError)
)

is_dict_or_list: ForeignTypeIs[dict | list] = cast(
    ForeignTypeIs[dict | list], foreign_instance_check(dict, list)
)

is_str_or_list: ForeignTypeIs[str | list] = cast(
    ForeignTypeIs[str | list], foreign_instance_check(str, list)
)

is_exact_dict: ForeignPredicate[dict] = foreign_exact_check(dict)

is_exact_str: ForeignPredicate[str] = foreign_exact_check(str)

is_exact_list: ForeignPredicate[list] = foreign_exact_check(list)

is_exact_int: ForeignPredicate[int] = foreign_exact_check(int)

is_exact_bool: ForeignPredicate[bool] = foreign_exact_check(bool)

is_exact_float: ForeignPredicate[float] = foreign_exact_check(float)

is_exact_tuple: ForeignPredicate[tuple] = foreign_exact_check(tuple)

is_exact_number: ForeignPredicate[int | float] = foreign_exact_check(int, float)

is_exact_list_or_tuple: ForeignPredicate[list | tuple] = foreign_exact_check(list, tuple)

is_exact_int_or_str: ForeignPredicate[int | str] = foreign_exact_check(int, str)

is_mapping: ForeignTypeIs[Mapping[str, object]] = cast(
    ForeignTypeIs[Mapping[str, object]], foreign_instance_check(Mapping)
)

is_mapping_or_text_bytes: ForeignTypeIs[Mapping[str, object] | str | bytes | bytearray] = cast(
    ForeignTypeIs[Mapping[str, object] | str | bytes | bytearray],
    foreign_instance_check(Mapping, str, bytes, bytearray),
)

is_sequence: ForeignTypeIs[Sequence[object]] = cast(
    ForeignTypeIs[Sequence[object]], foreign_instance_check(Sequence)
)

is_non_text_sequence: ForeignPredicate[Sequence[object]] = foreign_instance_check(Sequence, exclude=(str, bytes))

is_sized: ForeignTypeIs[Sized] = cast(ForeignTypeIs[Sized], foreign_instance_check(Sized))

is_path: ForeignTypeIs[Path] = cast(ForeignTypeIs[Path], foreign_instance_check(Path))

is_dataclass_missing: ForeignPredicate[object] = foreign_instance_check(_MISSING_TYPE)

is_dataclass_field: ForeignTypeIs[Field[object]] = cast(
    ForeignTypeIs[Field[object]], foreign_instance_check(Field)
)

@singledispatch
def finite_float(value: object) -> float | None:
    """Return `float(value)` if `value` is a finite non-boolean `int` or `float`, else `None`."""
    del value
    return None

@finite_float.register(bool)
def _finite_float_bool(value: bool) -> float | None:
    del value
    return None

@finite_float.register(int)
@finite_float.register(float)
def _finite_float_number(value: int | float) -> float | None:
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None

@singledispatch
def parse_finite_float(value: object) -> float | None:
    """Coerce a finite non-boolean number or numeric string to `float`, else `None`."""
    return finite_float(value)

@parse_finite_float.register(str)
def _parse_finite_float_str(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None

@singledispatch
def finite_float_from(mapping: object, *keys: str) -> float | None:
    """Return the first finite non-boolean float stored under `keys` in `mapping`, else `None`."""
    del mapping, keys
    return None

@finite_float_from.register(Mapping)
def _finite_float_from_mapping(
    mapping: Mapping[object, object],
    *keys: str,
) -> float | None:
    for key in keys:
        parsed = finite_float(mapping.get(key))
        if parsed is not None:
            return parsed
    return None



def http_request_bytes(
    url: str,
    *,
    method: str | None = None,
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> bytes:
    """Send one HTTP request and return the full response body bytes, closing the socket."""
    req = urllib.request.Request(
        url,
        data=data,
        headers=dict(headers) if headers else {},
        method=method,
    )
    if timeout is None:
        with urllib.request.urlopen(req) as resp:
            return resp.read()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_json_value(
    method: str,
    url: str,
    *,
    payload: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> object:
    """Send one HTTP JSON request and decode the JSON response value (`{}` on empty body)."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    raw = http_request_bytes(
        url,
        method=method,
        data=body,
        headers=req_headers,
        timeout=timeout,
    ).decode("utf-8")
    return json.loads(raw) if raw.strip() else {}


def http_json(
    method: str,
    url: str,
    *,
    payload: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send one HTTP JSON request and return a decoded JSON object dict (fails loud otherwise)."""
    decoded = http_json_value(
        method,
        url,
        payload=payload,
        headers=headers,
        timeout=timeout,
    )
    if not is_dict(decoded):
        raise TypeError(f"expected JSON object from {method} {url}, got {type(decoded).__name__}")
    return cast(dict, decoded)


def http_get_json_list(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> list[object]:
    """Send an HTTP GET expecting a JSON array response (fails loud otherwise)."""
    decoded = http_json_value("GET", url, headers=headers, timeout=timeout)
    if not is_list(decoded):
        raise TypeError(f"expected JSON array from GET {url}, got {type(decoded).__name__}")
    return cast(list[object], decoded)


def http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send an HTTP GET expecting a JSON object response."""
    return http_json("GET", url, headers=headers, timeout=timeout)


def http_post_json(
    url: str,
    payload: object,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send an HTTP POST with JSON `payload` expecting a JSON object response."""
    return http_json("POST", url, payload=payload, headers=headers, timeout=timeout)
