"""Custom function registration for any application on the kernel.

This module enables users to define custom processing functions via code editor
and have them automatically registered in the function registry. Custom functions
are persisted to disk and auto-loaded on startup.

Core Components:
    - CustomFunctionManager: Manages custom function lifecycle (register, load, delete)
    - ValidationError: Exception raised for invalid custom function code

Example (Processing):
    >>> from arraypipe.array_callable.custom_functions import CustomFunctionManager
    >>> manager = CustomFunctionManager()
    >>> code = '''
    ... from arraypipe.memory import numpy
    ...
    ... @numpy
    ... def my_function(image, scale=1.0):
    ...     return image * scale
    ... '''
    >>> funcs = manager.register_from_code(code, persist=True)
"""

import sys
import threading
from contextvars import ContextVar

from arraypipe.array_callable.custom_function_runtime import CustomFunctionRuntimeRegistry
from arraypipe.callable.custom_function_sources import ValidationError
from arraypipe.array_callable.custom_functions.manager import CustomFunctionManager


_CUSTOM_FUNCTION_LOADING_NAMES: ContextVar[frozenset[str]] = ContextVar(
    "_CUSTOM_FUNCTION_LOADING_NAMES",
    default=frozenset(),
)

__all__ = [
    "CustomFunctionManager",
    "ValidationError",
]


def __getattr__(name: str):
    loading_names = _CUSTOM_FUNCTION_LOADING_NAMES.get()
    if name.startswith("_") or name in loading_names:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )

    _load_custom_function_export(name)
    try:
        return globals()[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc


def _load_custom_function_export(name: str) -> None:
    if name in globals():
        return
    manager = CustomFunctionManager()
    file_path = manager.storage_dir / f"{name}.py"
    if not file_path.exists():
        return

    token = _CUSTOM_FUNCTION_LOADING_NAMES.set(
        _CUSTOM_FUNCTION_LOADING_NAMES.get() | {name}
    )
    try:
        manager.load_custom_function(name, publish_only_if_missing=True)
    finally:
        _CUSTOM_FUNCTION_LOADING_NAMES.reset(token)


CustomFunctionRuntimeRegistry.bind_export_module(sys.modules[__name__])
