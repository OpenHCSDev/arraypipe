"""Projection and registration entry points for custom processing functions."""

from __future__ import annotations

from collections.abc import Callable

from arraypipe.array_callable.application_function_registry import ApplicationFunctionRegistry
from arraypipe.array_callable.custom_function_runtime import (
    CustomFunctionMetadata,
    CustomFunctionRuntimeRegistry,
    EphemeralLifetime,
)
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.application import Application
from arraypipe.array_callable.unified_registry import FunctionMetadata



def project_custom_function(
    func: Callable,
    *,
    declaration_revision: str | None = None,
) -> FunctionMetadata:
    """Build one custom runtime projection without publishing mutable state."""
    registry = ApplicationFunctionRegistry.active()
    if declaration_revision is not None:
        vars(func)[FunctionContractAttribute.declaration_revision] = (
            declaration_revision
        )
    metadata = registry._metadata_for_function(
        func.__name__, func, "custom", metadata_type=CustomFunctionMetadata,
    )
    if metadata is None:
        raise ValueError(
            f"Function {func.__name__!r} is not an admitted {Application.active().display_name} declaration."
        )
    return metadata


def register_custom_function(func: Callable) -> Callable:
    """Project and publish one validated custom declaration."""
    metadata = project_custom_function(func)
    CustomFunctionRuntimeRegistry.for_metadata(metadata).publish(
        EphemeralLifetime,
    )
    return metadata.func
