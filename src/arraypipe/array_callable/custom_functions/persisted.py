from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.custom_function_runtime import CustomFunctionRuntimeRegistry
from arraypipe.callable.custom_function_sources import (
    CustomFunctionSourceSnapshot,
    ValidationError,
)
from arraypipe.array_callable.unified_registry import FunctionMetadata


@dataclass(frozen=True)
class PersistedCustomFunction(ABC):
    """
    One persisted custom-function source as the manager lists it.

    Attributes:
        name: Name the source file gives the function
        file_path: Path to source .py file
    """

    name: str
    file_path: Path

    @property
    @abstractmethod
    def list_label(self) -> str:
        """The text a list of custom functions shows for this source."""

    @property
    @abstractmethod
    def backend_label(self) -> str:
        """The memory type or scope, or why there is none."""

    @property
    @abstractmethod
    def status(self) -> str:
        """Whether the source is loaded, and the error when it is not."""


@dataclass(frozen=True)
class CustomFunctionLoadFailure(PersistedCustomFunction):
    """
    A persisted source that could not be loaded.

    Attributes:
        error: What preparing or publishing the source raised
    """

    error: Exception

    @property
    def message(self) -> str:
        return f"{type(self.error).__name__}: {self.error}"

    @property
    def line_number(self) -> int:
        """Source line of the error, 0 when the error has none."""
        return 0

    @property
    def list_label(self) -> str:
        return f"{self.name} (failed to load)"

    @property
    def backend_label(self) -> str:
        return "failed to load"

    @property
    def status(self) -> str:
        return f"Failed to load: {self.describe()}"

    def describe(self) -> str:
        """File, line and error as one line of text."""
        location = self.file_path.name
        if self.line_number:
            location = f"{location}, line {self.line_number}"
        return f"{location}: {self.message}"


@dataclass(frozen=True)
class CustomFunctionValidationFailure(CustomFunctionLoadFailure):
    """A persisted source rejected by custom-function validation."""

    error: ValidationError

    @property
    def message(self) -> str:
        return self.error.message

    @property
    def line_number(self) -> int:
        return self.error.line_number


@dataclass(frozen=True)
class CustomFunctionInfo(PersistedCustomFunction):
    """
    A persisted source that loaded.

    Attributes:
        contract: Original callable contract, also owning scope and memory type
    """

    contract: CallableContract

    @property
    def list_label(self) -> str:
        return self.name

    @property
    def status(self) -> str:
        return "Loaded"

    @property
    def memory_type(self) -> str | None:
        return self.contract.input_memory_type

    @property
    def doc(self) -> str:
        return self.contract.func.__doc__ or ""

    @property
    def backend_label(self) -> str:
        return self.memory_type or self.contract.execution_scope.label


def load_each_source(
    snapshots: tuple[CustomFunctionSourceSnapshot, ...],
    storage_dir: Path,
    prepare: Callable[[CustomFunctionSourceSnapshot], FunctionMetadata],
) -> tuple[dict[str, FunctionMetadata], tuple[CustomFunctionLoadFailure, ...]]:
    """Load each persisted source on its own: what loaded, and what failed.

    User source can raise anything while it is prepared or checked for
    publication. Each failure becomes a listed ``CustomFunctionLoadFailure``,
    so one source cannot hide the others and none is dropped.
    """
    prepared: dict[str, FunctionMetadata] = {}
    failures: list[CustomFunctionLoadFailure] = []
    for snapshot in snapshots:
        name = snapshot.source.function_name
        try:
            metadata = prepare(snapshot)
            CustomFunctionRuntimeRegistry.for_metadata(
                metadata
            ).ensure_can_publish_persisted()
        except ValidationError as error:
            failures.append(
                CustomFunctionValidationFailure(
                    name=name, file_path=storage_dir / snapshot.file_name, error=error
                )
            )
        except Exception as error:
            failures.append(
                CustomFunctionLoadFailure(
                    name=name, file_path=storage_dir / snapshot.file_name, error=error
                )
            )
        else:
            prepared[name] = metadata
    return prepared, tuple(failures)
