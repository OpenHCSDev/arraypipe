from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Self

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.execution_connection import (
    ExecutionConnectionFields,
    ExecutionConnectionSpec,
)
from arraypipe.registry import KeyedAutoRegistry

from formbridge.contracts import AgentError


class ViewerWindowErrorResultFactory(
    KeyedAutoRegistry,
    registry_key="registry_key",
):
    """Nominal constructor contract for viewer results with standard errors."""

    __registry__: ClassVar[dict[str, type[ViewerWindowErrorResultFactory]]] = {}

    @classmethod
    def registered_result_types(
        cls,
    ) -> tuple[type[ViewerWindowErrorResultFactory], ...]:
        return tuple(cls.__registry__.values())

    @classmethod
    def from_error(
        cls: type[Self],
        *,
        connection: ExecutionConnectionSpec,
        error: AgentError,
    ) -> Self:
        return cls.from_error_context(
            ViewerWindowErrorContext.from_error(
                connection=connection,
                error=error,
            )
        )

    @classmethod
    @abstractmethod
    def from_error_context(
        cls: type[Self],
        context: ViewerWindowErrorContext,
    ) -> Self:
        """Build an error result from one viewer-window error context."""


class ViewerWindowObservedErrorResultMixin(ViewerWindowErrorResultFactory):
    """Error constructor for viewer result DTOs with an observed flag."""

    @classmethod
    def from_error_context(
        cls: type[Self],
        context: ViewerWindowErrorContext,
    ) -> Self:
        return cls(
            schema_version=SCHEMA_VERSION,
            connection=context.connection,
            observed=False,
            errors=(context.error,),
        )


@dataclass(frozen=True, kw_only=True)
class ViewerWindowActiveDimensionsMixin(ViewerWindowObservedErrorResultMixin):
    """Shared active dimension-route, current step, and axis-label state."""

    active_dimension_label_route: str | None = None
    current_step: tuple[int, ...] = ()
    axis_labels: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class RouteKeyFields:
    """Shared optional route_key selector for viewer requests and results."""

    route_key: str | None = None


@dataclass(frozen=True, kw_only=True)
class RouteAxisIndexFields(RouteKeyFields):
    """Shared optional route_key and axis_indices selectors for viewer DTOs."""

    axis_indices: tuple[int, ...] | dict[str, int] | None = None


@dataclass(frozen=True, kw_only=True)
class ObservedResultFields:
    """Shared observed flag for viewer window result DTOs."""

    observed: bool


@dataclass(frozen=True, kw_only=True)
class ObservedAppliedResultFields(ObservedResultFields):
    """Shared observed and applied flags for mutating viewer window results."""

    applied: bool = False


@dataclass(frozen=True, kw_only=True)
class ObservedRouteFields(ObservedResultFields, RouteKeyFields):
    """Shared observed flag and optional route key for viewer window results."""


@dataclass(frozen=True, kw_only=True)
class ObservedRouteKeyMixin(ObservedResultFields, RouteAxisIndexFields):
    """Shared observed, route_key, axis_indices declarations."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewerWindowErrorContext(ExecutionConnectionFields):
    """Nominal source context for viewer result errors."""

    error: AgentError

    @classmethod
    def from_error(
        cls,
        *,
        connection: ExecutionConnectionSpec,
        error: AgentError,
    ) -> Self:
        return cls(
            connection=connection,
            error=error,
        )
