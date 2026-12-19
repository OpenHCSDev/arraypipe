"""Shared AutoRegisterMeta base for keyed nominal families."""

from __future__ import annotations

import copy
from abc import ABC
from collections.abc import Mapping
from enum import Enum
from typing import Any, ClassVar, Generic, Self, TypeVar, cast

from metaclass_registry import AutoRegisterMeta, RegistryKeyAttribute
from metaclass_registry.strategies import (
    EnumKeyedStrategyMixin,
    NominalTypeKeyedStrategyMixin,
)

_KeyedRegistryT = TypeVar("_KeyedRegistryT", bound="KeyedAutoRegistry")
_MethodEnumT = TypeVar("_MethodEnumT", bound=Enum)
_MethodStrategyT = TypeVar("_MethodStrategyT", bound="MethodKeyedStrategy[Any]")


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

    @classmethod
    def registered_members(cls: type[_KeyedRegistryT]) -> tuple[type[_KeyedRegistryT], ...]:
        """Return all concrete members registered on this family."""
        return tuple(
            cast(type[_KeyedRegistryT], member)
            for member in cls.__registry__.values()
        )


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


class BoundNominalTypeKeyedRegistry(NominalTypeKeyedRegistry):
    """Nominal-type-keyed strategy family whose instances bind their dispatched value."""

    value: Any
    value_context: ClassVar[str]

    def at(self, value: Any) -> Self:
        """Return a copy of this strategy bound to ``value``."""
        bound = copy.copy(self)
        bound.value = value
        return bound

    @classmethod
    def for_value(cls, value: Any) -> Self:
        """Select the registered strategy for ``value`` and bind it to ``value``."""
        return cls.require_nominal_value(
            value,
            context=cls.value_context,
        ).at(value)


class MethodKeyedStrategy(EnumKeyedStrategyMixin[_MethodEnumT], Generic[_MethodEnumT]):
    """Strategy families keyed by a ``method`` enum member.

    Declares ``__enum_member_attr__`` and ``for_method`` once so each strategy
    base inherits both instead of redeclaring them per family.
    """

    __enum_member_attr__: ClassVar[str] = "method"
    method: ClassVar[Any] = None
    method_label: ClassVar[str | None] = None

    @classmethod
    def for_method(
        cls: type[_MethodStrategyT],
        method: _MethodEnumT,
    ) -> _MethodStrategyT:
        """Instantiate the registered strategy for ``method``."""
        return cls.for_enum_member(method)


class DescribedSideEffectsMixin:
    """Shared ClassVar description and declared side-effect metadata."""

    __slots__ = ()

    description: ClassVar[str]
    side_effects: ClassVar[tuple[str, ...]] = ()


class SkipIfNoKeyLabelMixin:
    """Shared __skip_if_no_key__, label, tooltip declarations."""

    __skip_if_no_key__ = True
    label: ClassVar[str]
    tooltip: ClassVar[str]
    confirmation_required: ClassVar[bool] = True
