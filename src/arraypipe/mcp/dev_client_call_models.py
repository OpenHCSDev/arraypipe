"""Core tool-call and CLI-usage-error models for the Arraypipe MCP dev client."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from arraypipe.agent.capabilities import get_agent_capability
from arraypipe.agent.capability_declarations import LocalCapabilitySurfaceProfile
from python_introspect import JsonValue


class McpDevCliUsageError(argparse.ArgumentTypeError, ValueError):
    """Local command-line validation failure before an MCP call is made."""


@dataclass(frozen=True, slots=True)
class McpDevToolCall:
    """One MCP tool invocation issued against a fresh stdio server."""

    name: str
    arguments: dict[str, JsonValue]

    def require_surface_profile(
        self,
        profile: LocalCapabilitySurfaceProfile,
    ) -> None:
        """Reject a call absent from the selected declaration-derived surface."""

        try:
            capability = get_agent_capability(self.name)
        except KeyError as exc:
            raise McpDevCliUsageError(
                f"{self.name!r} is not a declared current-source capability."
            ) from exc
        if capability.supports_surface_profile(profile):
            return
        supported_profiles = LocalCapabilitySurfaceProfile.names_including(capability)
        surface_options = ", ".join(
            f"--surface {surface_name}" for surface_name in supported_profiles
        )
        raise McpDevCliUsageError(
            f"{self.name!r} is not available on the {profile.name!r} MCP surface. "
            f"Use one of: {surface_options}."
        )
