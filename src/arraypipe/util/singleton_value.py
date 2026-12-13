"""Type-identity value base for stateless picklable value singletons."""

from __future__ import annotations


class TypeIdentityValue:
    """Stateless value object whose equality, hash, and repr are its concrete class."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self)

    def __hash__(self) -> int:
        return hash(type(self))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
