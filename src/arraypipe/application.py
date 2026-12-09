"""The application running the kernel: its user directories and execution transport."""

from __future__ import annotations

from typing import ClassVar

from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.util.import_authority import RuntimeImportAuthority
from arraypipe.util.process_declaration import ProcessDeclaration
from arraypipe.util.xdg_paths import XdgAppPaths


class ApplicationNotActive(RuntimeError):
    """The kernel asked for application identity before an application activated."""


class Application(ProcessDeclaration):
    """One program built on the kernel (OpenHCS, personal-model, ...).

    The kernel never names an application: it asks the active one for its user
    directories, its execution transport and the package its child processes
    import. An application declares a member and its entry point activates it.
    """

    activation_variable = "ARRAYPIPE_APPLICATION"
    not_active_error = ApplicationNotActive

    name: ClassVar[str]
    """Directory and namespace name under the XDG roots."""
    zmq_config: ClassVar[CheckoutZMQConfig]
    """The application's execution transport configuration."""

    @classmethod
    def xdg_paths(cls) -> XdgAppPaths:
        """XDG data, cache, config and log locations under :attr:`name`."""

        return XdgAppPaths(cls.name)

    @classmethod
    def import_authority(cls) -> type[RuntimeImportAuthority]:
        """The package and import root the application's child processes start from."""

        return cls.zmq_config.import_authority
