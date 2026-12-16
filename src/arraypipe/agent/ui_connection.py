"""Running-UI bridge connection primitives composed by agent capabilities."""

from __future__ import annotations


from arraypipe.agent.capability_declarations import (
    AgentCapabilityInvocation,
    AgentFromFieldsInputMixin,
    AgentServiceInvocation,
)






class AgentUiConnectionMixin(AgentCapabilityInvocation):
    """Running-UI bridge connection resolved from the MCP connection request."""

    __slots__ = ()

    def tool_parameters(self, declaration, binder):
        return (
            *super().tool_parameters(declaration, binder),
            binder.ui_connection_parameter(),
        )

    def call_arguments(self, declaration, binder, arguments):
        return (
            *super().call_arguments(declaration, binder, arguments),
            binder.ui_connection(arguments),
        )

    def configure_cli(self, declaration, parser, cli):
        cli.configure_ui_connection(parser)
        super().configure_cli(declaration, parser, cli)

    def cli_tool_arguments(self, declaration, args, cli):
        return {
            **super().cli_tool_arguments(declaration, args, cli),
            **cli.ui_connection_arguments(args),
        }

    def cli_timeout_seconds(self, args, timeout_seconds, cli):
        return cli.ui_timeout_seconds(args, timeout_seconds)


class AgentConnectionRequestServiceInvocation(
    AgentUiConnectionMixin,
    AgentFromFieldsInputMixin,
    AgentServiceInvocation,
):
    __slots__ = ()
