"""Domain-agnostic debug inspection contracts for runtime values and projections."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar


class DebugValueProjector(ABC):
    """Nominal ABC for optional domain projectors passed during debug inspection."""

    @abstractmethod
    def project_debug_axis(
        self,
        plane_axis: Any,
        source_image_names: tuple[str, ...],
    ) -> DebugProjectionFactProvider | None:
        """Return an optional projection fact provider for ``plane_axis``."""


class DebugProjectionFactProvider(ABC):
    """Nominal contract for projection metadata contributing leading debug facts."""

    @abstractmethod
    def debug_projection_facts(self) -> tuple[str, ...]:
        """Return leading ``key=value`` summary facts for this projection."""


class DebugValueFactProvider(ABC):
    """Nominal contract for runtime values that project debug inspection facts."""

    _external_facts_providers: ClassVar[list[Callable[[object], list[str] | None]]] = []

    @classmethod
    def register_external_value_facts_provider(
        cls, provider: Callable[[object], list[str] | None]
    ) -> None:
        if provider not in cls._external_facts_providers:
            cls._external_facts_providers.append(provider)

    @classmethod
    def external_value_facts(cls, value: object) -> list[str] | None:
        for provider in cls._external_facts_providers:
            facts = provider(value)
            if facts is not None:
                return facts
        return None

    @abstractmethod
    def debug_value_facts(
        self,
        plane_projector: DebugValueProjector | None,
    ) -> tuple[list[str], DebugProjectionFactProvider | None]:
        """Return summary facts and optional projection for debug inspection."""


class DebugShapeProvider(ABC):
    """Nominal contract for runtime values exposing shape and dtype debug metadata."""

    _external_shape_providers: ClassVar[
        list[Callable[[object], tuple[tuple[int, ...] | None, str | None] | None]]
    ] = []

    @classmethod
    def register_external_shape_provider(
        cls,
        provider: Callable[[object], tuple[tuple[int, ...] | None, str | None] | None],
    ) -> None:
        if provider not in cls._external_shape_providers:
            cls._external_shape_providers.append(provider)

    @classmethod
    def external_debug_shape(
        cls, value: object
    ) -> tuple[tuple[int, ...] | None, str | None]:
        for provider in cls._external_shape_providers:
            result = provider(value)
            if result is not None:
                return result
        return None, None

    @abstractmethod
    def debug_shape(self) -> tuple[tuple[int, ...] | None, str | None]:
        """Return ``(shape, dtype)`` metadata for debug artifact references."""
