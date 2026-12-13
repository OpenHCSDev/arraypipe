"""Renderer modules for the Arraypipe MCP dev client."""

from __future__ import annotations

from importlib import import_module
from pkgutil import iter_modules

from arraypipe.application import Application, ApplicationNotActive

_registered_packages: set[str] = set()


def _register_renderer_package(package_name: str) -> None:
    if package_name in _registered_packages:
        return
    package = import_module(package_name)
    package_path = getattr(package, "__path__", None)
    if package_path is not None:
        for module_info in iter_modules(package_path):
            if module_info.ispkg:
                continue
            import_module(f"{package_name}.{module_info.name}")
    _registered_packages.add(package_name)


def ensure_dev_client_renderers_registered() -> None:
    """Import kernel and active-application renderer modules for AutoRegisterMeta."""
    _register_renderer_package(__name__)
    try:
        application = Application.active()
    except ApplicationNotActive:
        return
    for package_name in application.mcp_renderer_packages:
        _register_renderer_package(package_name)


__all__ = ("ensure_dev_client_renderers_registered",)
