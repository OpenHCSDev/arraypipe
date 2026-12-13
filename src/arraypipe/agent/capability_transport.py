from __future__ import annotations

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.metadata import distributions
from inspect import Parameter
from types import UnionType
from typing import TypeAlias, get_args, get_type_hints

from python_introspect import JsonValue

from arraypipe.application import Application


class CapabilityCliProjection(ABC):
    """The dev-client argument primitives a capability invocation composes into its command."""

    @staticmethod
    @abstractmethod
    def configure_request(parser: ArgumentParser, request_type: type) -> None:
        ...

    @staticmethod
    @abstractmethod
    def request_tool_arguments(args: Namespace, request_type: type) -> dict[str, JsonValue]:
        ...


class CapabilityTransportSemanticsABC(ABC):
    """Nominal owner of one MCP transport's server-facing semantics."""

    @abstractmethod
    def server_instructions(self) -> str:
        """Render instructions for the capability surface exposed here."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class AgentScalarInputContract:
    """Nominal contract for a scalar transport field without a request DTO."""

    field_name: str
    default_value: str | None = None

    @property
    def schema_name(self) -> str:
        return self.field_name

    def for_contract_configure_cli(self, parser) -> None:
        """Handle contract presence for AgentScalarInputMixin.configure_cli."""
        if self.default_value is None:
            parser.add_argument(self.field_name)
        else:
            parser.add_argument(self.field_name, nargs='?', default=self.default_value)

    def for_contract_tool_parameters(self):
        """Handle contract presence for AgentScalarInputMixin.tool_parameters."""
        return Parameter.empty if self.default_value is None else self.default_value


@dataclass(frozen=True, slots=True)
class AgentResultFamilyContract:
    """Actual producer alternatives and their existing external nominal identity.

    MCP's advertised owner is an external metadata fact, not the entire result
    family. Keep those questions distinct while deriving decode membership from
    the producer's declared union. No presentation roster owns that membership.
    """

    advertised_contract: type
    producer: Callable[..., object]

    @property
    def result_type(self) -> UnionType:
        return get_type_hints(self.producer, include_extras=True)["return"]

    @property
    def result_types(self) -> tuple[type, ...]:
        return get_args(self.result_type)

    @property
    def schema_name(self) -> str:
        return self.advertised_contract.__name__

    @classmethod
    def contract_result_types(cls, contract: object) -> tuple[type, ...]:
        """Return concrete output types declared by one capability output contract."""
        if contract is None:
            return ()
        if isinstance(contract, cls):
            return contract.result_types
        return (require_agent_type_contract(contract),)


AgentContract: TypeAlias = type | AgentScalarInputContract | AgentResultFamilyContract


def _contract_schema_name(contract: AgentContract) -> str:
    if isinstance(contract, type):
        return contract.__name__
    return contract.schema_name


def require_agent_type_contract(contract: AgentContract | None) -> type:
    if isinstance(contract, AgentResultFamilyContract):
        return contract.advertised_contract
    if not isinstance(contract, type):
        raise TypeError(f"Expected agent type contract, got {contract!r}.")
    return contract


def _keyword_parameter(name: str, annotation: object, default: object) -> Parameter:
    return Parameter(name, Parameter.KEYWORD_ONLY, default=default, annotation=annotation)


TOPIC_ID_INPUT = AgentScalarInputContract("topic_id", default_value="pipeline_model")


SYMBOL_ID_INPUT = AgentScalarInputContract("symbol_id")


@dataclass(frozen=True, slots=True)
class CapabilityWireName(ABC):
    """A capability's name within any application; the application qualifies it on the wire."""

    path: str

    @abstractmethod
    def qualified(self, application: type[Application]) -> str:
        """The final MCP tool name or resource URI under ``application``."""

    @property
    def attribute(self) -> str:
        """The Python attribute the capability namespace exposes it as."""
        return self.path.replace("/", "_").replace("-", "_").replace(":", "_")


@dataclass(frozen=True, slots=True)
class ToolName(CapabilityWireName):
    """A tool, named under the application's prefix (``openhcs_health_check``)."""

    def qualified(self, application: type[Application]) -> str:
        return application.qualified_name(self.path)


@dataclass(frozen=True, slots=True)
class ResourceName(CapabilityWireName):
    """A resource, addressed under the application's RFC 3986 URI scheme."""

    def qualified(self, application: type[Application]) -> str:
        return application.resource_uri(self.path)


def tool_name(suffix: str) -> str:
    """The wire name of one tool, under the active application's prefix."""
    return ToolName(suffix).qualified(Application.active())


def resource_name(path: str) -> str:
    """The URI of one resource, under the active application's scheme."""
    return ResourceName(path).qualified(Application.active())


@cache
def _load_capability_extensions() -> None:
    """Load optional capability declarations from the application's entry-point group."""
    group = f"{Application.active().name}.agent.capability_extensions"
    extensions = tuple(
        extension
        for distribution in distributions()
        for extension in distribution.entry_points
        if extension.group == group
    )
    for extension in extensions:
        try:
            extension.load()
        except ModuleNotFoundError as error:
            extension_root = extension.module.partition(".")[0]
            missing_root = (error.name or "").partition(".")[0]
            if missing_root != extension_root:
                raise
