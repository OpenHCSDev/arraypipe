"""Kernel command declarations for the Arraypipe MCP dev client."""

from __future__ import annotations

from arraypipe.mcp.package_discovery import ensure_application_packages_registered

_registered_packages: set[str] = set()


def ensure_dev_client_commands_registered() -> None:
    """Import kernel and active-application command modules for AutoRegisterMeta."""
    ensure_application_packages_registered(
        __name__,
        lambda application: application.mcp_command_packages,
        _registered_packages,
    )


__all__ = ("ensure_dev_client_commands_registered",)
