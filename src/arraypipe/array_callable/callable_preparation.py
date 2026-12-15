"""Callable and registry preparation declarations for cache prewarming."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

from arraypipe.array_callable.callable_contract import CallableProjection
from arraypipe.callable.callable_declarations import OptionalModuleCallableNameFields
from arraypipe.callable.callable_declared_fields import DeclaredCallable
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.array_callable.processing_preparation import (
    AutoRegisterRegistryPreparation,
    CompilerPreparedAutoRegisterFamily,
    PreparationOperation,
)



class PrepareRegisteredFamilyCompilerPreparedAutoRegisterFamily(CompilerPreparedAutoRegisterFamily):
    """Shared prepare_registered_family override beneath CompilerPreparedAutoRegisterFamily."""

    @classmethod
    def prepare_registered_family(cls) -> None:
        for operation in cls.cache_preparation_operations():
            operation.prepare()


@dataclass(frozen=True, slots=True)
class ModuleRegistryPreparation(PreparationOperation):
    """Derive the same registry owners for parent preparation and child caches."""

    module_name: str

    @property
    def identity(self) -> Hashable:
        return ("module-registry", self.module_name)

    def execute(self) -> None:
        AutoRegisterRegistryPreparation.for_modules(
            (importlib.import_module(self.module_name),)
        ).prepare_registered_families()

    def cache_operations(self) -> tuple[PreparationOperation, ...]:
        return tuple(
            operation
            for family in AutoRegisterRegistryPreparation.for_modules(
                (importlib.import_module(self.module_name),)
            ).registry_owners(
                required_base=CompilerPreparedAutoRegisterFamily,
            )
            for operation in family.cache_preparation_operations()
        )


@dataclass(frozen=True, slots=True)
class DeclaredHookPreparation(PreparationOperation):
    """Own hook execution once; contextual leaves supply only identity policy."""

    hook: Callable[..., object]

    def execute(self) -> None:
        self.hook()

    def cache_operations(self) -> tuple[PreparationOperation, ...]:
        """A hook bound to a declared operation is that operation's cache work."""
        operation = PreparationOperation.from_bound_hook(self.hook)
        return (self,) if operation is None else operation.cache_operations()

    _child_preparation_policies: ClassVar[list[Callable[[], bool]]] = []

    @classmethod
    def register_child_preparation_policy(
        cls,
        policy: Callable[[], bool],
    ) -> None:
        """Register a domain policy enabling child-process hook cache preparation."""
        if policy not in cls._child_preparation_policies:
            cls._child_preparation_policies.append(policy)

    def can_prepare_in_child(self) -> bool:
        """True when an active domain policy allows child-process hook preparation."""
        return any(policy() for policy in self._child_preparation_policies)


@dataclass(frozen=True, slots=True)
class ModuleHookPreparation(DeclaredHookPreparation):
    module_name: str

    @property
    def identity(self) -> Hashable:
        return ("module", self.module_name, id(self.hook))


@dataclass(frozen=True, slots=True)
class CallableHookPreparation(
    OptionalModuleCallableNameFields,
    DeclaredHookPreparation,
):
    @property
    def identity(self) -> Hashable:
        module_label = "<unknown>" if self.module_name is None else self.module_name
        return (
            "callable",
            f"{module_label}.{self.function_name}",
            (str(self.hook.__module__), str(self.hook.__qualname__)),
        )


@dataclass(frozen=True, slots=True)
class CallablePreparation:
    """Project declared operations lazily in their original effect order."""

    projection: CallableProjection

    @classmethod
    def from_callable(cls, func: Callable[..., object]) -> CallablePreparation:
        return cls(CallableProjection.from_callable(func))

    def operations(self) -> Iterator[PreparationOperation]:
        """Read later hook declarations only after preceding operations finish."""
        module_name = self.projection.module_name
        if module_name is not None:
            yield ModuleRegistryPreparation(module_name)
            module = importlib.import_module(module_name)
            hook = DeclaredCallable().read(
                vars(module).get(FunctionContractAttribute.processing_prepare),
                owner=f"Module {module_name}.{FunctionContractAttribute.processing_prepare}",
            )
            if hook is not None:
                yield ModuleHookPreparation(hook, module_name)
        hook = DeclaredCallable().read(
            self.projection.namespace.get(FunctionContractAttribute.processing_prepare),
            owner=f"{self.projection.name!r}.{FunctionContractAttribute.processing_prepare}",
        )
        if hook is not None:
            yield CallableHookPreparation(
                hook,
                module_name=module_name,
                function_name=self.projection.name,
            )

    def prepare(self) -> None:
        for operation in self.operations():
            operation.prepare()

    def prepared_callable(self) -> Any:
        """Keep ready library references or prepare live authored targets before validation."""
        resolved = self.projection.declared_callable()
        if self.projection.has_published_signature():
            return resolved
        for target in CallableProjection.from_callable(resolved).prepare_targets():
            CallablePreparation.from_callable(target).prepare()
        return resolved

    @classmethod
    def prepare_for_serving(
        cls,
        callables: Iterable[Callable[..., object]],
        status_callback: Callable[[str], None],
    ) -> None:
        """Prepare every callable, then complete the registries their modules use.

        Only this step completes lazy registries, so none is first discovered
        during compilation or execution. Preparing one callable does not.
        """
        preparations = tuple(cls.from_callable(func) for func in callables)
        for preparation in preparations:
            preparation.prepare()
            status_callback(
                f"Prepared callable {preparation.projection.module_name}.{preparation.projection.name}"
            )
        status_callback("Completing the registries prepared callables use")
        AutoRegisterRegistryPreparation.for_modules(
            importlib.import_module(module_name)
            for module_name in dict.fromkeys(
                preparation.projection.module_name for preparation in preparations
            )
            if module_name is not None
        ).discover_registries()

    def cache_sources(self) -> Iterator[PreparationOperation]:
        module_name = self.projection.module_name
        if module_name is not None:
            yield ModuleRegistryPreparation(module_name)

    def hooks(self) -> tuple[DeclaredHookPreparation, ...]:
        """The declared hooks, which load the kernels the registries cached."""
        return tuple(
            operation
            for operation in self.operations()
            if isinstance(operation, DeclaredHookPreparation)
        )
