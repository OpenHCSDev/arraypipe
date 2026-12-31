from __future__ import annotations

import argparse
import json
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable
from contextlib import AbstractContextManager, nullcontext
from typing import ClassVar, cast

from arraypipe.agent.capabilities import get_agent_capability, get_capability_registry
from arraypipe.agent.capability_declarations import AgentCapabilityDeclaration
from arraypipe.agent.capability_transport import require_agent_type_contract
from arraypipe.mcp.dev_client_call_models import McpDevCliUsageError, McpDevToolCall
from arraypipe.mcp.dev_client_cli_models import mcp_dev_command_key
from arraypipe.mcp.dev_client_commands import ensure_dev_client_commands_registered
from arraypipe.mcp.dev_client_models import (
    McpDevToolBatchResponse,
    McpDevToolListResponse,
)
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import call_mcp_session
from arraypipe.mcp.dev_client_transport import open_mcp_dev_session
from arraypipe.mcp.dev_client_wire_models import (
    DEFAULT_CALL_TIMEOUT_SECONDS,
    McpDevClientPhase,
    McpDevServerSpec,
    captured_server_stderr_tail,
)
from metaclass_registry import AutoRegisterMeta, register_once
from metaclass_registry.own_declarations import OwnDeclarations
from python_introspect import JsonValue, to_jsonable
import inspect
from formbridge.contracts import AgentCliArgumentSpec, AgentCliRequest
from arraypipe.agent.dto.execution import RuntimeServerConnectionToolRequest
from arraypipe.mcp.control_timeout import McpUiBridgeTimeoutPolicy
from arraypipe.mcp.dev_client_cli_models import (
    add_runtime_connection_options,
    add_ui_connection_options,
    add_viewer_connection_options,
    add_viewer_port_argument,
)
from arraypipe.mcp.dev_client_cli_options import (
    ui_tool_arguments,
    viewer_connection_arguments,
    from_payload,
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
        return from_payload(request.as_tool_arguments())


McpDevCliProjection._active_projection = McpDevCliProjection



class McpDevCommandSpec(OwnDeclarations, ABC, metaclass=AutoRegisterMeta):
    """Nominal parser, execution, and rendering owner for one MCP dev command."""

    __registry__: ClassVar[dict[str, type[McpDevCommandSpec]]] = {}
    __registry_key__ = "command"
    __key_extractor__ = mcp_dev_command_key
    __skip_if_no_key__ = True

    command: str
    help: ClassVar[str | None] = None
    aliases: ClassVar[tuple[str, ...]] = ()
    execution_phase: ClassVar[McpDevClientPhase] = McpDevClientPhase.CALL_TOOL
    default_timeout_seconds: ClassVar[float] = DEFAULT_CALL_TIMEOUT_SECONDS
    json_help: ClassVar[str] = (
        "Render the complete MCP JSON response instead of a compact summary."
    )

    @classmethod
    def all_specs(cls) -> tuple[McpDevCommandSpec, ...]:
        ensure_dev_client_commands_registered()
        explicit_specs = tuple(
            command_spec_type() for command_spec_type in cls.__registry__.values()
        )
        return (*explicit_specs, *generated_mcp_dev_command_specs())

    @classmethod
    def for_name(cls, command_name: str) -> McpDevCommandSpec:
        ensure_dev_client_commands_registered()
        command_spec_type = cls.__registry__.get(command_name)
        if command_spec_type is not None:
            return command_spec_type()
        generated_spec = generated_mcp_dev_command_spec_for_name(command_name)
        if generated_spec is not None:
            return generated_spec
        raise KeyError(command_name)

    def register_parser(
        self,
        subparsers: argparse._SubParsersAction,
        command_options: argparse.ArgumentParser,
    ) -> None:
        parser = subparsers.add_parser(
            self.command,
            aliases=self.parser_aliases(),
            help=self.parser_help(),
            parents=[command_options],
        )
        parser.set_defaults(command=self.command)
        self.configure_parser(parser)
        self.configure_json_option(parser)
        self.configure_reflected_parser(parser)

    def configure_json_option(self, parser: argparse.ArgumentParser) -> None:
        """Every command can render its complete MCP JSON response."""
        parser.add_argument("--json", action="store_true", help=self.json_help)

    def parser_help(self) -> str:
        return self.help or self.command

    def parser_aliases(self) -> tuple[str, ...]:
        return self.aliases

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific CLI arguments."""

    def configure_reflected_parser(self, parser: argparse.ArgumentParser) -> None:
        """Add options reflected from declarations owned outside the command."""

    def prepare_input(
        self,
        args: argparse.Namespace,
        *,
        stdin_context: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        """Resolve declaration-owned input before building or submitting calls."""

    @abstractmethod
    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        """Build MCP tool calls for this command."""

    async def run(
        self,
        server_spec: McpDevServerSpec,
        args: argparse.Namespace,
    ) -> McpDevToolBatchResponse | McpDevToolListResponse:
        """Execute this command through one initialized MCP dev session."""
        self.prepare_input(args)
        prepared_calls = self.calls_from_args(args)
        for call in prepared_calls:
            call.require_surface_profile(server_spec.surface_profile)
        phase = McpDevClientPhase.START_SERVER
        with tempfile.TemporaryFile(
            mode="w+",
            encoding="utf-8",
            errors="replace",
        ) as server_stderr:
            try:
                async with open_mcp_dev_session(
                    server_spec,
                    server_stderr,
                    initialize_timeout_seconds=self.timeout_seconds(args),
                    use_resident_server=args.resident_server,
                ) as session:
                    phase = self.execution_phase
                    payload = await self.run_session(
                        session,
                        args,
                        prepared_calls=prepared_calls,
                    )
                    phase = McpDevClientPhase.TEARDOWN
                    return payload
            except McpDevCliUsageError:
                raise
            except Exception as exc:
                return self.transport_failure_response(
                    server_spec,
                    phase,
                    exc,
                    server_stderr_tail=captured_server_stderr_tail(server_stderr),
                )

    async def run_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolBatchResponse | McpDevToolListResponse:
        """Execute this command through an already initialized stdio session."""
        return await self._execute_session(
            session,
            args,
            timeout_seconds=self.timeout_seconds(args),
            prepared_calls=prepared_calls,
        )

    async def _execute_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        timeout_seconds: float,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolBatchResponse | McpDevToolListResponse:
        return await call_mcp_session(
            session,
            (self.calls_from_args(args) if prepared_calls is None else prepared_calls),
            timeout_seconds=timeout_seconds,
        )

    def timeout_seconds(self, args: argparse.Namespace) -> float:
        """Return the timeout shared by initialization and this command's calls."""
        return max(args.timeout_seconds, self.default_timeout_seconds)

    def transport_failure_response(
        self,
        server_spec: McpDevServerSpec,
        phase: McpDevClientPhase,
        exception: Exception,
        *,
        server_stderr_tail: str | None,
    ) -> McpDevToolBatchResponse | McpDevToolListResponse:
        """Project a transport exception into this command's response shape."""
        return McpDevToolBatchResponse.from_transport_failure(
            server_spec,
            phase,
            exception,
            server_stderr_tail=server_stderr_tail,
        )

    def render_result(self, response, args: argparse.Namespace) -> str:
        """Render the command's response: full JSON on request, else compact."""
        if self.requests_json_output(args):
            return json.dumps(to_jsonable(response), indent=2, sort_keys=True)
        return self.render_compact(response, args)

    def render_compact(self, response, args: argparse.Namespace) -> str:
        """Compact presentation; commands without a renderer show the JSON."""
        del args
        return json.dumps(to_jsonable(response), indent=2, sort_keys=True)

    def requests_json_output(self, args: argparse.Namespace) -> bool:
        """Project this command's declared output selection for shared rendering."""
        return args.json


class CapabilityBackedCommandSpec(McpDevCommandSpec):
    """Command whose primary MCP tool capability is declared on the command."""

    capability: type[AgentCapabilityDeclaration] | None = None
    __capability_registry__: ClassVar[
        dict[type[AgentCapabilityDeclaration], type[CapabilityBackedCommandSpec]]
    ] = {}

    def __init_subclass__(cls, **kwargs: JsonValue) -> None:
        super().__init_subclass__(**kwargs)
        capability = cls.capability
        if capability is None:
            return
        register_once(
            cast(dict[Hashable, object], cls.__capability_registry__),
            capability,
            cls,
            registry_name="capability command spec",
        )

    def _require_capability(self) -> type[AgentCapabilityDeclaration]:
        capability = self.capability
        if capability is None:
            raise TypeError(
                f"{type(self).__name__} must declare a capability."
            )
        return capability

    @classmethod
    def for_capability_name(
        cls,
        tool_name: str,
    ) -> CapabilityBackedCommandSpec | None:
        ensure_dev_client_commands_registered()
        try:
            capability = get_agent_capability(tool_name)
        except KeyError:
            return None
        command_spec_type = cls.__capability_registry__.get(capability)
        if command_spec_type is not None:
            return command_spec_type()
        return generated_mcp_dev_command_spec_for_capability(capability)

    @classmethod
    def require_command_for_capability(
        cls,
        capability: type[AgentCapabilityDeclaration],
    ) -> str:
        if spec := cls.for_capability_name(capability.name or ""):
            return spec.command
        raise AssertionError(
            f"MCP dev client exposes no command for {capability.__name__}."
        )

    def parser_help(self) -> str:
        return self.help or self._require_capability().title

    def parser_aliases(self) -> tuple[str, ...]:
        return self.aliases or self._require_capability().cli_aliases

    def output_renderer(self) -> type[McpDevOutputRenderer] | None:
        output_contract = self._require_capability().output_contract
        if output_contract is None:
            return None
        return McpDevOutputRenderer.for_output_contract(
            require_agent_type_contract(output_contract)
        )

    def configure_reflected_parser(self, parser: argparse.ArgumentParser) -> None:
        renderer = self.output_renderer()
        if renderer is not None:
            renderer.render_options_type.configure_cli_parser(parser)

    def render_compact(self, response, args: argparse.Namespace) -> str:
        renderer = self.output_renderer()
        if renderer is None:
            return super().render_compact(response, args)
        return renderer.render(
            response, renderer.render_options_type.from_cli_args(args)
        )

    def render_call_result(self, response) -> str:
        """A generic ``call`` renders with the renderer's default options."""
        renderer = self.output_renderer()
        if renderer is None:
            return super().render_compact(response, argparse.Namespace())
        return renderer.render(response)


class SingleToolCommandSpec(CapabilityBackedCommandSpec):
    """Command that maps to one MCP tool call."""

    @property
    def tool_name(self) -> str:
        capability = self._require_capability()
        name = capability.name
        if name is None:
            raise TypeError(f"{capability.__name__} must declare a wire_name.")
        return name

    def tool_arguments(self, args: argparse.Namespace) -> dict[str, JsonValue]:
        return {}

    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        try:
            tool_arguments = self.tool_arguments(args)
        except McpDevCliUsageError:
            raise
        except (TypeError, ValueError) as exc:
            # Manual command projections construct the same declaration-owned
            # request DTOs as generated commands. Preserve their validation as
            # a local usage failure instead of a transport failure or traceback.
            raise McpDevCliUsageError(str(exc)) from exc
        return (
            McpDevToolCall(
                self.tool_name,
                tool_arguments,
            ),
        )


class GeneratedCapabilityCommandSpec(SingleToolCommandSpec):
    """Command projected from a capability declaration through its invocation."""

    capability: type[AgentCapabilityDeclaration]

    def __init__(self, capability: type[AgentCapabilityDeclaration]) -> None:
        cli_command = capability.cli_command
        if cli_command is None:
            raise ValueError(
                f"Capability {capability.__name__} does not declare a cli_command."
            )
        self.capability = capability
        self.command = cli_command

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        self.capability.invocation.configure_cli(
            self.capability, parser, McpDevCliProjection.active()
        )

    def tool_arguments(self, args: argparse.Namespace) -> dict[str, JsonValue]:
        return self.capability.invocation.cli_tool_arguments(
            self.capability, args, McpDevCliProjection.active()
        )

    def timeout_seconds(self, args: argparse.Namespace) -> float:
        return self.capability.invocation.cli_timeout_seconds(
            args, super().timeout_seconds(args), McpDevCliProjection.active()
        )


def generated_mcp_dev_command_specs() -> tuple[CapabilityBackedCommandSpec, ...]:
    explicit_capabilities = frozenset(
        CapabilityBackedCommandSpec.__capability_registry__
    )
    return tuple(
        GeneratedCapabilityCommandSpec(capability)
        for capability in get_capability_registry().capabilities
        if capability.for_capability_generated_mcp_dev_command_specs(
            explicit_capabilities
        )
    )


def generated_mcp_dev_command_spec_for_name(
    command_name: str,
) -> CapabilityBackedCommandSpec | None:
    for command_spec in generated_mcp_dev_command_specs():
        if command_spec.command == command_name:
            return command_spec
    return None


def generated_mcp_dev_command_spec_for_capability(
    capability: type[AgentCapabilityDeclaration],
) -> CapabilityBackedCommandSpec | None:
    if (
        not capability.has_cli_command()
        or capability in CapabilityBackedCommandSpec.__capability_registry__
    ):
        return None
    return GeneratedCapabilityCommandSpec(capability)
