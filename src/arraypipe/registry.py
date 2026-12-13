"""Shared AutoRegisterMeta base for keyed nominal families."""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from typing import Any, ClassVar, TypeVar, cast

from metaclass_registry import AutoRegisterMeta, RegistryKeyAttribute
from metaclass_registry.strategies import NominalTypeKeyedStrategyMixin

_KeyedRegistryT = TypeVar("_KeyedRegistryT", bound="KeyedAutoRegistry")


class KeyedAutoRegistry(ABC, metaclass=AutoRegisterMeta):
    """Auto-registered nominal family keyed by one declared ClassVar."""

    __slots__ = ()
    __skip_if_no_key__ = True
    __registry_key__: ClassVar[str]
    __registry__: ClassVar[Mapping[str, type[KeyedAutoRegistry]]]

    def __init_subclass__(
        cls,
        *,
        registry_key: str | None = None,
        **kwargs: object,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if registry_key is not None:
            cls.__registry_key__ = registry_key
            if "__registry__" not in cls.__dict__:
                cls.__registry__ = {}
            if registry_key not in cls.__dict__:
                setattr(cls, registry_key, None)

    @classmethod
    def named(cls: type[_KeyedRegistryT], name: str) -> type[_KeyedRegistryT] | None:
        """Return the member registered under ``name``, or ``None`` if unknown."""
        return cast(type[_KeyedRegistryT] | None, cls.__registry__.get(name))


class NominalTypeKeyedRegistry(
    NominalTypeKeyedStrategyMixin, ABC, metaclass=AutoRegisterMeta
):
    """Auto-registered nominal-type-keyed strategy family."""

    __slots__ = ()

    def __init_subclass__(
        cls,
        *,
        registry_family: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if registry_family:
            cls.__registry_key__ = RegistryKeyAttribute.VALUE_TYPE_LABEL.value
            cls.__skip_if_no_key__ = True
            if "__registry__" not in cls.__dict__:
                cls.__registry__ = {}


class MethodKeyedStrategy:
    """Strategy families keyed by a ``method`` enum member.

    Declares ``__enum_member_attr__`` once so each strategy base inherits it
    instead of redeclaring it per family.
    """

    __enum_member_attr__: ClassVar[str] = "method"
    method: ClassVar[Any] = None
    method_label: ClassVar[str | None] = None

