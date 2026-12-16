"""Picklable function references for FunctionStep transport."""

from __future__ import annotations

from arraypipe.application import FromActiveApplication

import dataclasses
import inspect
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.callable_declaration_values import CallableDeclaration
from arraypipe.callable.callable_declarations import (
    CallableImportIdentity,
    CallableReferenceBase,
    RegistryFunctionReferenceContract,
    importable_function as declared_importable_function,
)
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.array_callable.registry_service import RegistryService
from arraypipe.array_callable.unified_registry import FunctionMetadata
from pycodify import FormatContext, PythonSourceLiteral, SourceFragment, imported_name


DeclarationT = TypeVar("DeclarationT", bound=CallableDeclaration)


class ModuleExportFunctionSource:
    """Source capability for a callable exported unchanged by its module."""

    import_identity: CallableImportIdentity

    @property
    def source_import_identity(self) -> CallableImportIdentity:
        return self.import_identity

    def source_expression(self, imported_name: str) -> str:
        return imported_name


@dataclass(frozen=True, kw_only=True)
class FunctionReference(PythonSourceLiteral, CallableReferenceBase):
    """Picklable callable identity plus its callable declaration."""

    import_identity: CallableImportIdentity
    composite_key: str
    declaration: CallableDeclaration = dataclasses.field(
        default_factory=CallableDeclaration
    )
    declaration_revision: str | None = None

    @property
    def function_name(self) -> str:
        """Return the declaration name from the sole import identity owner."""

        return self.import_identity.function_name

    @property
    def original_module(self) -> str:
        """Return the declaration module from the sole import identity owner."""

        return self.import_identity.module_name

    @property
    @abstractmethod
    def source_import_identity(self) -> CallableImportIdentity:
        """Import authority used to reconstruct this declaration in Python."""

    @abstractmethod
    def source_expression(self, imported_name: str) -> str:
        """Render through the source authority, including pycodify name aliases."""

    def source_fragment(self, context: FormatContext) -> SourceFragment:
        identity = self.source_import_identity
        name = imported_name(identity.module_name, identity.function_name, context)
        return SourceFragment(self.source_expression(name.code), name.imports)

    @abstractmethod
    def resolve(self) -> Callable:
        """Resolve this reference through its nominal transport authority."""

    @classmethod
    def resolve_callable(cls, func: Callable | FunctionReference) -> Callable:
        """Resolve a FunctionReference or return a plain callable unchanged."""
        return func.resolve() if isinstance(func, cls) else func

    @classmethod
    def normalize_callable_or_reference(
        cls,
        func: object,
        *,
        normalize_reference: Callable[[FunctionReference], FunctionReference],
        normalize_plain: Callable[[Callable], Callable],
    ) -> object:
        """Normalize a callable transport value at the FunctionReference boundary."""
        if isinstance(func, cls):
            return normalize_reference(func)
        if callable(func):
            return normalize_plain(func)
        return func

    def require_current_declaration(self, resolved: Callable) -> Callable:
        """Return ``resolved`` only when its source proof matches compilation."""

        expected = self.declaration_revision
        if expected is None:
            return resolved
        current = vars(resolved).get(FunctionContractAttribute.declaration_revision)
        if current != expected:
            raise RuntimeError(
                f"Function declaration {self.original_module}.{self.function_name} "
                "changed after this reference was compiled; recompile the pipeline."
            )
        validation = vars(resolved).get(
            FunctionContractAttribute.declaration_validation
        )
        if validation is not None:
            validation()
        return resolved


@dataclass(frozen=True, kw_only=True)
class ImportableFunctionReference(ModuleExportFunctionSource, FunctionReference):
    """Reference whose callable identity is owned by a Python module export."""

    def resolve(self) -> Callable:
        resolved = declared_importable_function(
            self.original_module,
            self.function_name,
        )
        if callable(resolved):
            return self.require_current_declaration(resolved)
        raise RuntimeError(
            f"Python function {self.original_module}.{self.function_name} "
            "is not importable in this process."
        )


@dataclass(frozen=True, kw_only=True)
class RegistryFunctionReference(FunctionReference, RegistryFunctionReferenceContract):
    """Reference whose callable identity is owned by a function registry."""

    # Rendered source spells a registry reference as a call of this export.
    registry_lookup = FromActiveApplication(
        lambda application: CallableImportIdentity(
            module_name=application.function_registry_module,
            function_name="get_function",
        )
    )

    def __post_init__(self) -> None:
        registry_name, separator, function_key = self.composite_key.partition(":")
        if not separator or not registry_name or not function_key:
            raise ValueError(
                "Registry function references require a '<registry>:<key>' "
                f"composite key, got {self.composite_key!r}."
            )

    @property
    def registry_name(self) -> str:
        """Return the registry owner derived from the canonical composite key."""

        return self.composite_key.partition(":")[0]

    @property
    def source_import_identity(self) -> CallableImportIdentity:
        return self.registry_lookup

    def source_expression(self, imported_name: str) -> str:
        return f"{imported_name}({self.composite_key!r})"

    def resolve(self) -> Callable:
        return RegistryService.resolve_function_reference(self)


@dataclass(frozen=True, kw_only=True)
class ModuleExportRegistryFunctionReference(
    ModuleExportFunctionSource, RegistryFunctionReference,
):
    """Direct source import with registry-owned transport and wrapper identity."""


def function_reference(func: Callable) -> FunctionReference:
    """Convert a callable to a picklable FunctionReference."""
    lookup = RegistryService.for_callable(func)
    resolved_reference = lookup.resolved_reference()
    if resolved_reference is not None:
        return dataclasses.replace(
            resolved_reference, declaration=_callable_declaration(func)
        )

    registry_match = lookup.declared_metadata()
    if registry_match is not None:
        return _registry_reference(
            registry_match,
            declaration=_callable_declaration(registry_match[1].func),
        )

    original_func = inspect.unwrap(func)
    imported = declared_importable_function(
        original_func.__module__,
        original_func.__name__,
    )
    if imported is func:
        return _python_reference(func, declaration=_callable_declaration(func))

    registry_match = lookup.metadata()
    if registry_match is not None:
        return _registry_reference(
            registry_match,
            declaration=_callable_declaration(registry_match[1].func),
        )

    raise RuntimeError(
        f"Function {original_func.__name__} "
        f"(module: {original_func.__module__}) not found in registry or "
        "importable module attribute - cannot create reference"
    )


def _callable_declaration(func: Callable) -> CallableDeclaration:
    return with_raw_function_reference(
        CallableContract.from_callable(func).declaration
    )


def with_raw_function_reference(declaration: DeclarationT) -> DeclarationT:
    """Carry a raw processing callable as its transport reference."""
    raw_processing_function = declaration.raw_processing_function
    if not callable(raw_processing_function):
        return declaration
    return dataclasses.replace(
        declaration,
        raw_processing_function=_raw_processing_function_reference(
            raw_processing_function
        ),
    )


def _raw_processing_function_reference(func: Callable) -> FunctionReference:
    original_func = inspect.unwrap(func)
    imported = declared_importable_function(
        original_func.__module__,
        original_func.__name__,
    )
    empty_declaration = CallableDeclaration()
    if imported is func:
        return _python_reference(func, declaration=empty_declaration)

    registry_match = RegistryService.for_callable(func).metadata()
    if registry_match is not None:
        return _registry_reference(registry_match, declaration=empty_declaration)

    raise RuntimeError(
        f"Raw processing function {original_func.__name__} "
        f"(module: {original_func.__module__}) has no importable or "
        "registered nominal owner."
    )


def _registry_reference(
    registry_match: tuple[str, FunctionMetadata],
    *,
    declaration: CallableDeclaration,
) -> FunctionReference:
    composite_key, function_metadata = registry_match
    declaration = declaration.for_declaration_registry_reference(function_metadata)
    identity = function_metadata.import_identity
    exported = declared_importable_function(
        identity.module_name, identity.function_name,
    )
    reference_type = (
        ModuleExportRegistryFunctionReference
        if exported is function_metadata.func
        else RegistryFunctionReference
    )
    return reference_type(
        import_identity=identity,
        composite_key=composite_key,
        declaration=declaration,
        declaration_revision=_declaration_revision(function_metadata.func),
    )


def _python_reference(
    func: Callable,
    *,
    declaration: CallableDeclaration,
) -> FunctionReference:
    original_func = inspect.unwrap(func)
    return ImportableFunctionReference(
        import_identity=CallableImportIdentity.from_callable(original_func),
        composite_key=f"python:{original_func.__module__}:{original_func.__name__}",
        declaration=declaration,
        declaration_revision=_declaration_revision(func),
    )


def _declaration_revision(func: Callable) -> str | None:
    revision = vars(func).get(FunctionContractAttribute.declaration_revision)
    if revision is None:
        return None
    if not isinstance(revision, str) or not revision:
        raise TypeError(
            f"{func.__module__}.{func.__name__} declares an invalid source "
            "revision proof."
        )
    return revision
