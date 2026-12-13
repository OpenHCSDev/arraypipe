"""Nominal JSON projection base classes registered once with ``to_jsonable``."""

from __future__ import annotations

from typing import Any, ClassVar, Self

from arraypipe.registry import KeyedAutoRegistry
from metaclass_registry import AutoRegisterMeta
from python_introspect import JsonValue, to_jsonable


class Jsonable:
    """Mixin for owned values that project themselves into JSON-native data."""

    __slots__ = ()

    def to_jsonable(self) -> JsonValue:
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement to_jsonable()."
        )


class MappingJsonable(Jsonable):
    """Mixin for owned values whose JSON projection is ``self.to_mapping()``."""

    __slots__ = ()

    def to_mapping(self) -> JsonValue:
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement to_mapping()."
        )

    @classmethod
    def from_mapping(cls, values: Any) -> Self:
        raise NotImplementedError(
            f"{cls.__qualname__} must implement from_mapping()."
        )

    def to_jsonable(self) -> JsonValue:
        return self.to_mapping()


class JsonableTypeMeta(Jsonable, AutoRegisterMeta):
    """Metaclass for owned declaration classes that project themselves to JSON."""

    def to_jsonable(cls) -> JsonValue:
        raise NotImplementedError(
            f"{cls.__qualname__} metaclass must implement to_jsonable()."
        )

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: object, handler: object):
        """Serialize declaration-class defaults in Pydantic JSON schemas via ``to_jsonable``."""
        del source_type, handler
        from pydantic_core import core_schema

        return core_schema.any_schema(
            serialization=core_schema.plain_serializer_function_ser_schema(to_jsonable)
        )


@to_jsonable.register(Jsonable)
def _jsonable_value(value: Jsonable) -> JsonValue:
    return value.to_jsonable()


class NamedJsonableRegistry(KeyedAutoRegistry, metaclass=JsonableTypeMeta):
    """Named keyed registry family whose concrete members serialize to ``cls.name``."""

    name: ClassVar[str | None] = None

    @classmethod
    def to_jsonable(cls) -> str:
        if cls.name is None:
            raise TypeError(f"{cls.__name__} is abstract and has no wire name.")
        return cls.name
