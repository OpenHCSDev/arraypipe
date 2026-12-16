from __future__ import annotations

import argparse
import inspect
from typing import ClassVar

from formbridge.contracts import AgentCliArgumentSpec, AgentCliRequest
from python_introspect import JsonValue

from arraypipe.agent.dto.execution import RuntimeServerConnectionToolRequest
from arraypipe.mcp.control_timeout import McpUiBridgeTimeoutPolicy
from arraypipe.mcp.dev_client_call_models import McpDevCliUsageError
from arraypipe.mcp.dev_client_cli_models import (
    add_runtime_connection_options,
    add_ui_connection_options,
    add_viewer_connection_options,
    add_viewer_port_argument,
)
from arraypipe.mcp.dev_client_cli_options import (
    McpToolArguments,
    ui_tool_arguments,
    viewer_connection_arguments,
)
from arraypipe.mcp.dev_client_cli_parsers import add_request_factory_option
from arraypipe.mcp.dev_client_wire_models import mcp_tool_timeout_seconds
from arraypipe.agent.capability_transport import CapabilityCliProjection


def _runtime_connection_parameter_names() -> frozenset[str]:
    return frozenset(
        inspect.signature(RuntimeServerConnectionToolRequest.from_fields).parameters
    )


def _request_factory_parameters(
    request_type: type[AgentCliRequest],
) -> tuple[inspect.Parameter, ...]:
    runtime_connection_names = (
        _runtime_connection_parameter_names()
        if RuntimeServerConnectionToolRequest.accepts_request_type(request_type)
        else frozenset()
    )
    return tuple(
        parameter
        for parameter in inspect.signature(
            request_type.agent_cli_factory()
        ).parameters.values()
        if parameter.name not in runtime_connection_names
    )


def _argument_flags(
    field_name: str,
    argument_spec: AgentCliArgumentSpec,
) -> tuple[str, ...]:
    if argument_spec.positional:
        return (field_name,)
    if argument_spec.flags:
        return argument_spec.flags
    return (f"--{field_name.replace('_', '-')}",)


def _argument_kwargs(argument_spec: AgentCliArgumentSpec) -> dict[str, object]:
    declared = {
        "nargs": argument_spec.nargs,
        "action": argument_spec.action,
        "help": argument_spec.help,
    }
    return {key: value for key, value in declared.items() if value is not None}


class McpDevCliProjection(CapabilityCliProjection):
    """Dev-client argument primitives a capability invocation composes."""

    _active_projection: ClassVar[type[McpDevCliProjection]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        McpDevCliProjection._active_projection = cls

    @classmethod
    def active(cls) -> type[McpDevCliProjection]:
        return cls._active_projection

    @staticmethod
    def configure_ui_connection(parser: argparse.ArgumentParser) -> None:
        add_ui_connection_options(parser)

    @staticmethod
    def ui_connection_arguments(args: argparse.Namespace) -> dict[str, JsonValue]:
        return ui_tool_arguments(args, timeout_ms=args.timeout_ms)

    @staticmethod
    def ui_timeout_seconds(args: argparse.Namespace, timeout_seconds: float) -> float:
        """Keep the MCP deadline outside the request-owned bridge deadline."""
        return mcp_tool_timeout_seconds(
            McpUiBridgeTimeoutPolicy.resolve(args.timeout_ms),
            timeout_seconds=timeout_seconds,
        )

    @staticmethod
    def configure_viewer_connection(parser: argparse.ArgumentParser) -> None:
        add_viewer_port_argument(parser)
        add_viewer_connection_options(parser)

    @staticmethod
    def viewer_connection_arguments(args: argparse.Namespace) -> dict[str, JsonValue]:
        return viewer_connection_arguments(args)

    @staticmethod
    def configure_request(parser: argparse.ArgumentParser, request_type: type) -> None:
        if not issubclass(request_type, AgentCliRequest):
            return
        if RuntimeServerConnectionToolRequest.accepts_request_type(request_type):
            add_runtime_connection_options(parser, include_port=True)
        request_factory = request_type.agent_cli_factory()
        argument_specs = {
            argument_spec.field_name: argument_spec
            for argument_spec in request_type.agent_cli_argument_specs()
        }
        for parameter in _request_factory_parameters(request_type):
            argument_spec = argument_specs.get(parameter.name)
            flags = (
                (f"--{parameter.name.replace('_', '-')}",)
                if argument_spec is None
                else _argument_flags(parameter.name, argument_spec)
            )
            kwargs = {} if argument_spec is None else _argument_kwargs(argument_spec)
            add_request_factory_option(
                parser,
                request_factory,
                parameter.name,
                *flags,
                **kwargs,
            )

    @staticmethod
    def request_tool_arguments(
        args: argparse.Namespace,
        request_type: type,
    ) -> dict[str, JsonValue]:
        if not issubclass(request_type, AgentCliRequest):
            return {}
        argument_values = vars(args)
        uses_runtime_connection_options = (
            RuntimeServerConnectionToolRequest.accepts_request_type(request_type)
        )
        field_names = (
            *(
                _runtime_connection_parameter_names()
                if uses_runtime_connection_options
                else ()
            ),
            *(parameter.name for parameter in _request_factory_parameters(request_type)),
        )
        try:
            request = request_type.agent_cli_factory()(
                **{
                    field_name: argument_values[field_name]
                    for field_name in field_names
                    if field_name in argument_values
                }
            )
        except (TypeError, ValueError) as exc:
            raise McpDevCliUsageError(str(exc)) from exc
        return McpToolArguments.from_payload(request.as_tool_arguments())


McpDevCliProjection._active_projection = McpDevCliProjection
