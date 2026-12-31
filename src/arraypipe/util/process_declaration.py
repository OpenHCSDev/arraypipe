"""Declarations one process activates and the processes it spawns inherit."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable
from typing import ClassVar, Generic, TypeVar


DeclaredType = TypeVar("DeclaredType")
_ACTIVATION_LISTENERS: dict[type[ProcessDeclaration], list[Callable[[], object]]] = {}


class ProcessDeclaration(Generic[DeclaredType]):
    """A declaration exactly one member of which is active in a process.

    A declaring base names the environment variable that carries the active
    member's ``module:qualname`` to child processes (execution servers,
    spawned workers, viewers), which inherit it as they inherit ``sys.path``.
    A domain's or application's entry point calls :meth:`activate_entry_point`
    before the kernel is used.
    """

    activation_variable: ClassVar[str]
    """Environment variable carrying the active member to child processes."""
    not_active_error: ClassVar[type[RuntimeError]]
    """Raised when the kernel asks for the active member before activation."""
    config_modules: ClassVar[tuple[str, ...]] = ()
    """Modules declaring global-config sections loaded before field injection."""
    extension_modules: ClassVar[tuple[str, ...]] = ()
    """Modules that register members of kernel families on first registry access."""

    @classmethod
    def declaring_base(cls) -> type[ProcessDeclaration]:
        """The base that declares :attr:`activation_variable` for this member."""

        for klass in cls.__mro__:
            if "activation_variable" in klass.__dict__:
                return klass
        raise TypeError(f"{cls.__qualname__} inherits no declaring base.")

    @classmethod
    def declaration_name(cls) -> str:
        """Boundary spelling a child process decodes with :meth:`from_declaration_name`."""

        return f"{cls.__module__}:{cls.__qualname__}"

    @classmethod
    def on_activate(cls, callback: Callable[[], object]) -> None:
        """Register a listener invoked whenever a member of this family activates."""

        base = cls.declaring_base()
        listeners = _ACTIVATION_LISTENERS.setdefault(base, [])
        if callback not in listeners:
            listeners.append(callback)

    @classmethod
    def activate(cls) -> None:
        """Make this member the active one of this process and its children."""

        base = cls.declaring_base()
        if cls is base:
            raise TypeError(f"Activate a declared member, not the {base.__qualname__} base.")
        base._active = cls
        os.environ[base.activation_variable] = cls.declaration_name()
        for listener in tuple(_ACTIVATION_LISTENERS.get(base, ())):
            listener()

    @classmethod
    def activate_entry_point(cls) -> None:
        """Activate the member this process inherited, else this entry point's."""

        inherited = os.environ.get(cls.declaring_base().activation_variable)
        (cls if inherited is None else cls.from_declaration_name(inherited)).activate()

    @classmethod
    def from_declaration_name(cls, declaration_name: str) -> type[ProcessDeclaration]:
        """The member ``declaration_name`` spells, importing its declaring module."""

        return resolve_subclass_declaration(cls.declaring_base(), declaration_name)

    @classmethod
    def inherit(cls) -> None:
        """Activate the member this process inherited from its parent, if any.

        The kernel package calls this before any kernel module loads, so the
        member's declaring module (and the application package it imports) never
        loads halfway through a kernel module that reads the active member.
        """

        base = cls.declaring_base()
        if base.__dict__.get("_active") is not None or base.activation_variable not in os.environ:
            return
        declaration_name = os.environ[base.activation_variable]
        declaring_module = sys.modules.get(declaration_name.partition(":")[0])
        if declaring_module is not None and declaring_module.__spec__._initializing:
            # The child's first kernel import came from inside the declaring module itself
            # (an application's launcher imports the application). Its member is not defined
            # yet; the module activates it when it finishes loading.
            return
        base.from_declaration_name(declaration_name).activate()

    @classmethod
    def active_or_none(cls) -> type[DeclaredType] | None:
        """The active member of the declaring family, or ``None`` if none is active."""

        base = cls.declaring_base()
        base.inherit()
        return base.__dict__.get("_active")

    @classmethod
    def active(cls) -> type[DeclaredType]:
        """The active member of the declaring family, which may be a sibling of ``cls``."""

        member = cls.active_or_none()
        if member is None:
            base = cls.declaring_base()
            raise base.not_active_error(
                f"No {base.__qualname__} is active; the entry point must call "
                f"<{base.__qualname__}>.activate_entry_point() before the kernel is used."
            )
        return member


def resolve_subclass_declaration(
    base: type[DeclaredType],
    declaration_name: str,
) -> type[DeclaredType]:
    """Import ``module:qualname`` and verify that it subclasses ``base``."""
    module_name, _sep, qualname = declaration_name.partition(":")
    if not (module_name.strip() and qualname.strip()):
        raise ValueError(
            f"{declaration_name!r} must use 'package.module:ClassName' syntax."
        )
    member: object = importlib.import_module(module_name.strip())
    for part in qualname.strip().split("."):
        member = getattr(member, part)
    if not (isinstance(member, type) and issubclass(member, base)):
        raise TypeError(f"{declaration_name!r} does not name a {base.__qualname__}.")
    return member
