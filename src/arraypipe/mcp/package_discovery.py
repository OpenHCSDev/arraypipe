"""Shared module-package discovery for MCP dev-client registries."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pkgutil import iter_modules

from arraypipe.application import Application, ApplicationNotActive


def import_package_modules(package_name: str, registered: set[str]) -> None:
    """Import every direct module in ``package_name`` once for AutoRegisterMeta."""
    if package_name in registered:
        return
    package = import_module(package_name)
    package_path = getattr(package, "__path__", None)
    if package_path is not None:
        for module_info in iter_modules(package_path):
            if module_info.ispkg:
                continue
            import_module(f"{package_name}.{module_info.name}")
    registered.add(package_name)


def ensure_application_packages_registered(
    kernel_package: str,
    application_packages: Callable[[type[Application]], tuple[str, ...]],
    registered: set[str],
) -> None:
    """Import kernel and active-application registry modules once."""
    import_package_modules(kernel_package, registered)
    try:
        application = Application.active()
    except ApplicationNotActive:
        return
    for package_name in application_packages(application):
        import_package_modules(package_name, registered)
