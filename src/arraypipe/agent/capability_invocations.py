from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from inspect import Parameter
from typing import ClassVar

from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentCapabilityInvocation,
    AgentDataclassInputMixin,
    AgentServiceInvocation,
    CapabilityMcpBinder,
    CapabilityTransport,
)
from arraypipe.agent.capability_exposition import CapabilityKind
from arraypipe.agent.capability_transport import (
    AgentScalarInputContract,
    _keyword_parameter,
)
from arraypipe.agent.dto.config import ConfigPatch
from arraypipe.authoring.session.operations import SessionOperation


@dataclass(frozen=True, slots=True)
class AgentFunctionInvocation(AgentCapabilityInvocation):
    """Execute a context-free function."""

    function: Callable[..., object]

    def execute(self, context: object, *arguments: object) -> object:
        del context
        return self.function(*arguments)


class AgentServerHealthInvocation(AgentCapabilityInvocation):
    """Process health owned by the serving transport; answers while stale."""

    __slots__ = ()

    allow_stale_server = True

    def execute(self, context: CapabilityMcpBinder, *arguments: object) -> object:
        del arguments
        return context.server_health()

    def execution_context(self, binder: CapabilityMcpBinder) -> CapabilityMcpBinder:
        return binder


class AgentResourceInvocationMixin(AgentCapabilityInvocation):
    """A no-argument read registered as an MCP resource instead of a tool."""

    __slots__ = ()

    kind: ClassVar[CapabilityKind] = CapabilityKind.RESOURCE

    def bind_mcp(
        self,
        declaration: type[AgentCapabilityDeclaration],
        binder: CapabilityMcpBinder,
    ) -> None:
        binder.register_resource(declaration, self)


class AgentResourceFunctionInvocation(
    AgentResourceInvocationMixin,
    AgentFunctionInvocation,
):
    __slots__ = ()


class AgentResourceServiceInvocation(
    AgentResourceInvocationMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


class AgentScalarInputMixin(AgentCapabilityInvocation):
    """One string declared by the capability's ``AgentScalarInputContract``."""

    __slots__ = ()

    @staticmethod
    def scalar_contract(
        declaration: type[AgentCapabilityDeclaration],
    ) -> AgentScalarInputContract:
        contract = declaration.input_contract
        if not isinstance(contract, AgentScalarInputContract):
            raise TypeError(
                f"{declaration.__name__} requires AgentScalarInputContract, "
                f"got {contract!r}."
            )
        return contract

    def tool_parameters(self, declaration, binder):
        contract = self.scalar_contract(declaration)
        return (
            _keyword_parameter(
                contract.field_name,
                str,
                (contract.for_contract_tool_parameters()),
            ),
            *super().tool_parameters(declaration, binder),
        )

    def call_arguments(self, declaration, binder, arguments):
        return (
            arguments[self.scalar_contract(declaration).field_name],
            *super().call_arguments(declaration, binder, arguments),
        )

    def configure_cli(self, declaration, parser, cli):
        contract = self.scalar_contract(declaration)
        contract.for_contract_configure_cli(parser)
        super().configure_cli(declaration, parser, cli)

    def cli_tool_arguments(self, declaration, args, cli):
        field_name = self.scalar_contract(declaration).field_name
        return {
            field_name: vars(args)[field_name],
            **super().cli_tool_arguments(declaration, args, cli),
        }


class AgentScalarServiceInvocation(AgentScalarInputMixin, AgentServiceInvocation):
    __slots__ = ()


class AgentDataclassRequestServiceInvocation(
    AgentDataclassInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


class AgentConfigPatchInputMixin(AgentCapabilityInvocation):
    """``ConfigPatch`` input with its values supplied as one JSON object."""

    __slots__ = ()

    def tool_parameters(self, declaration, binder):
        config_type_field, values_field = dataclass_fields(ConfigPatch)
        return (
            _keyword_parameter(config_type_field.name, str, Parameter.empty),
            _keyword_parameter(values_field.name, dict | None, None),
            *super().tool_parameters(declaration, binder),
        )

    def call_arguments(self, declaration, binder, arguments):
        config_type_field, values_field = dataclass_fields(ConfigPatch)
        values = arguments[values_field.name]
        return (
            ConfigPatch(
                config_type=arguments[config_type_field.name],
                values={} if values is None else dict(values),
            ),
            *super().call_arguments(declaration, binder, arguments),
        )


class AgentCompactActionsProjectionMixin(AgentCapabilityInvocation):
    """MCP-side action compaction owned by the widget-tree result DTO."""

    __slots__ = ()

    def tool_parameters(self, declaration, binder):
        return (
            *super().tool_parameters(declaration, binder),
            _keyword_parameter("compact_actions", bool, True),
        )

    def invoke(self, declaration, binder, arguments):
        return super().invoke(declaration, binder, arguments).as_jsonable(
            compact_actions=bool(arguments["compact_actions"]),
        )


class AgentConfigPatchServiceInvocation(
    AgentConfigPatchInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class AgentCapabilityRegistryRequestInvocation(
    AgentDataclassInputMixin,
    AgentCapabilityInvocation,
):
    """Typed query whose execution context is the surface-selected registry."""

    method: Callable[..., object]

    def execute(self, context: object, *arguments: object) -> object:
        return self.method(context, *arguments)

    def execution_context(self, binder: CapabilityMcpBinder) -> object:
        return binder.selected_registry


class HostedTransportCapabilityMixin:
    """Nominal opt-in for capabilities audited as safe on a hosted server."""

    transport_availability: ClassVar[tuple[CapabilityTransport, ...]] = (
        CapabilityTransport.LOCAL_STDIO,
        CapabilityTransport.HOSTED_STREAMABLE_HTTP,
    )


@dataclass(frozen=True, slots=True)
class SessionOperationInvocation(AgentDataclassInputMixin, AgentCapabilityInvocation):
    """Invoke one session operation on the context's session."""

    operation: type[SessionOperation]

    def execute(self, context: object, *arguments: object) -> object:
        (request,) = arguments
        return self.operation.invoke(context.session, request)
