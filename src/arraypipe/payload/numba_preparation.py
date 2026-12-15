"""Numba-backed persistent CPU kernel cache preparation."""

from __future__ import annotations

from collections.abc import Hashable
from typing import ClassVar

from arraypipe.array_callable.callable_preparation import (
    DeclaredHookPreparation,
    PrepareRegisteredFamilyCompilerPreparedAutoRegisterFamily,
)
from arraypipe.array_callable.processing_preparation import (
    CompilerPreparedAutoRegisterFamily,
    PreparationOperation,
)
from arraypipe.payload.numba_runtime import NUMBA_RUNTIME
from arraypipe.util.process_environment import ProcessEnvironment


class PersistentNumbaKernelPreparation(CompilerPreparedAutoRegisterFamily):
    """Isolate declared persistent CPU kernel cache preparation."""

    @classmethod
    def requires_persistent_kernel_cache(cls) -> bool:
        """Declared pure kernel operations require a persistent Numba cache."""
        return True

    @classmethod
    def can_prepare_in_child(cls) -> bool:
        """A forked child compiles for the server wherever Numba persists.

        Numba always has a cache for a ``cache=True`` kernel: ``NUMBA_CACHE_DIR``,
        else ``__pycache__`` beside the source, else its per-user directory. It
        refuses to define the kernel otherwise.
        """
        return (
            NUMBA_RUNTIME.is_available
            and ProcessEnvironment.cpu_only_mode()
            and cls.requires_persistent_kernel_cache()
        )


class RegisteredNumbaKernelPreparation(
    PrepareRegisteredFamilyCompilerPreparedAutoRegisterFamily,
    PersistentNumbaKernelPreparation,
    PreparationOperation,
):
    """Derive independent pure-kernel obligations from each declared registry.

    This abstract parent has no registry. Concrete AutoRegisterMeta declarations
    own their registries; the common parent owns identity, operation derivation
    and successful parent preparation.
    """

    __registry_key__ = "__name__"
    __registry__: ClassVar[dict[str, type[RegisteredNumbaKernelPreparation]]]

    @property
    def identity(self) -> Hashable:
        return type(self)

    @classmethod
    def cache_preparation_operations(cls) -> tuple[PreparationOperation, ...]:
        return tuple(declaration() for declaration in cls.__registry__.values())


DeclaredHookPreparation.register_child_preparation_policy(
    PersistentNumbaKernelPreparation.can_prepare_in_child
)
