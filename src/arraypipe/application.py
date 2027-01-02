"""The application running the kernel: its user directories and execution transport."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Generic, TypeVar

from formbridge.core.log_utils import LogFileInfo
from packaging.requirements import Requirement
from zmqruntime.config import NonBlankString
from zmqruntime.messages import EndpointApplication

from arraypipe.agent.knowledge_layout import KnowledgeLayoutBase, NoKnowledgeLayout
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.util.import_authority import RuntimeImportAuthority
from arraypipe.util.process_declaration import Process
from arraypipe.util.xdg_paths import XdgAppPaths

T = TypeVar("T")


class ApplicationNotActive(RuntimeError):
    """The kernel asked for application identity before an application activated."""


class ApplicationDistribution(ABC):
    """How an application is installed, which fixes the distributions it declares."""

    @abstractmethod
    def requirements(self) -> tuple[Requirement, ...]:
        """The third-party distributions the application declares, with their markers."""

    @abstractmethod
    def distribution_name(self) -> str:
        """The installed Python distribution name, if this application is packaged."""


@dataclass(frozen=True, slots=True)
class InstalledDistribution(ApplicationDistribution):
    """An application installed as the Python distribution ``name``."""

    name: str

    def requirements(self) -> tuple[Requirement, ...]:
        return tuple(Requirement(value) for value in importlib.metadata.requires(self.name) or ())

    def distribution_name(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class SourceCheckout(ApplicationDistribution):
    """An application run from its source tree, declaring no third-party distributions."""

    def requirements(self) -> tuple[Requirement, ...]:
        return ()

    def distribution_name(self) -> str:
        raise LookupError(
            "Source-checkout application does not declare an installed Python distribution."
        )


class Application(Process["Application"]):
    """One program built on the kernel (OpenHCS, personal-model, ...).

    The kernel never names an application: it asks the active one for its user
    directories, its execution transport and the package its child processes
    import. An application declares a member and its entry point activates it.
    """

    activation_variable = "ARRAYPIPE_APPLICATION"
    not_active_error = ApplicationNotActive

    name: ClassVar[str]
    """Directory and namespace name under the XDG roots."""
    package_name: ClassVar[str | None] = None
    """Top-level Python package imported by child processes; defaults to :attr:`name`."""
    display_name: ClassVar[str]
    """The name people read, e.g. in catalog messages."""
    version: ClassVar[str]
    """The running release, which endpoints compare before exchanging requests."""
    distribution: ClassVar[ApplicationDistribution]
    """How the application is installed; its requirements decide which optional modules are cataloged."""
    zmq_config: ClassVar[CheckoutZMQConfig]
    """The application's execution transport configuration."""
    function_library_package: ClassVar[str]
    """Package whose modules declare the application's function-library registries."""
    native_function_package: ClassVar[str]
    """Package whose modules declare the application's own callables, cataloged under :attr:`name`."""
    function_registry_module: ClassVar[str] = "arraypipe.array_callable.registry_service"
    """Module exporting ``get_function``, through which rendered sources look up registry callables."""
    execution_launcher_module: ClassVar[str] = (
        "arraypipe.runtime.zmq.function_catalog_server"
    )
    """Module a child process runs to launch the execution server or prepare its capabilities."""

    gui_module_name: ClassVar[str | None] = None
    """Python module launched with ``python -m`` when restarting the desktop GUI; defaults to ``<name>.pyqt_gui``."""

    mcp_module_name: ClassVar[str | None] = None
    """Python module launched with ``python -m`` by the MCP dev client and server restarts; defaults to ``<name>.mcp``."""

    agent_profile_module: ClassVar[str | None] = None
    """Module declaring the application's ``AgentProfile``; ``None`` presents the kernel's own."""
    agent_profile_modules: ClassVar[tuple[str, ...]] = ()
    """Derived 0-or-1 tuple of ``agent_profile_module`` for branch-free loading."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        profile_module = cls.__dict__.get("agent_profile_module")
        if profile_module:
            cls.agent_profile_modules = (profile_module,)
        if (
            "name" in cls.__dict__
            and not any("zmq_config" in base.__dict__ for base in cls.__mro__)
        ):
            pkg = cls.package_name or cls.name
            module = sys.modules.get(cls.__module__)
            authority_name = f"_{cls.__name__}ImportAuthority"
            authority_cls = dataclass(frozen=True, slots=True)(
                type(
                    authority_name,
                    (RuntimeImportAuthority,),
                    {
                        "__module__": cls.__module__,
                        "__qualname__": authority_name,
                        "__annotations__": {"package_name": ClassVar[str]},
                        "package_name": pkg,
                    },
                )
            )
            config_name = f"_{cls.__name__}ZMQConfig"
            config_cls = dataclass(frozen=True, slots=True)(
                type(
                    config_name,
                    (CheckoutZMQConfig,),
                    {
                        "__module__": cls.__module__,
                        "__qualname__": config_name,
                        "__annotations__": {
                            "ipc_socket_prefix": NonBlankString,
                            "app_name": NonBlankString,
                            "socket_root_env": ClassVar[str],
                            "socket_root_dir_name": ClassVar[str],
                            "import_authority": ClassVar[type[RuntimeImportAuthority]],
                        },
                        "ipc_socket_prefix": f"{cls.uri_scheme()}-zmq",
                        "app_name": cls.name,
                        "socket_root_env": cls.environment_variable("SOCKET_ROOT"),
                        "socket_root_dir_name": f".{cls.name}",
                        "import_authority": authority_cls,
                    },
                )
            )
            if module is not None:
                setattr(module, authority_name, authority_cls)
                setattr(module, config_name, config_cls)
            cls.zmq_config = config_cls()

    knowledge_layout: ClassVar[KnowledgeLayoutBase] = NoKnowledgeLayout()
    """Where the application keeps the documents its agents read; defaults to empty."""

    basic_interface_document_id: ClassVar[str | None] = None
    """Knowledge-base document id opened by manager context-help buttons; ``None`` omits deep links."""

    agent_plugin_manifest_path: ClassVar[Path | None] = None
    """Repository-relative path to the application's agent skill plugin manifest."""

    extra_log_prefixes: ClassVar[tuple[str, ...]] = ()
    """Additional filename prefixes recognized as logs belonging to this application."""

    mcp_renderer_packages: ClassVar[tuple[str, ...]] = ()
    """Additional package names declaring application-specific MCP dev-client renderers."""

    mcp_command_packages: ClassVar[tuple[str, ...]] = ()
    """Additional package names declaring application-specific MCP dev-client commands."""

    viewer_visualizer_modules: ClassVar[tuple[str, ...]] = ()
    """Module names declaring managed viewer visualizers registered on ManagedViewerLifecycleMixin."""

    github_repository: ClassVar[str | None] = None
    """GitHub ``owner/repo`` hosting official desktop releases, or ``None`` if update checks are unused."""

    @classmethod
    def xdg_paths(cls) -> XdgAppPaths:
        """XDG data, cache, config and log locations under :attr:`name`."""

        return XdgAppPaths(cls.name)

    @classmethod
    def import_authority(cls) -> type[RuntimeImportAuthority]:
        """The package and import root the application's child processes start from."""

        return cls.zmq_config.import_authority

    @classmethod
    def endpoint_application(cls) -> EndpointApplication:
        """The identity this application's endpoints declare and check in their handshake."""

        return EndpointApplication(identifier=cls.name, version=cls.version)

    @classmethod
    def log_file_prefix(cls, role: str) -> str:
        """Prefix of the log files one endpoint role writes, e.g. ``openhcs_zmq_server_port_``."""

        return f"{cls.name}_{role}_"

    @classmethod
    def log_prefixes(cls) -> tuple[str, ...]:
        """Filename prefixes of log files owned by this application."""

        return (
            f"{cls.name}_",
            "pyqt_gui_subprocess_",
            "zmq_worker_",
            *cls.extra_log_prefixes,
        )

    @classmethod
    def classify_extra_log_file(cls, log_path: Path) -> LogFileInfo | None:
        """Classify application-specific log files beyond generic kernel/ZMQ roles."""

        del log_path
        return None

    @classmethod
    def require_agent_plugin_manifest_path(cls) -> Path:
        """Return the declared plugin manifest path relative to the knowledge repo root."""

        if cls.agent_plugin_manifest_path is None:
            raise ValueError(
                f"{cls.__name__} does not declare agent_plugin_manifest_path."
            )
        return cls.agent_plugin_manifest_path

    @classmethod
    def skill_receipt_filename(cls) -> str:
        """Filename recording managed skill sync ownership for this application."""

        return f".{cls.name}-skill.json"

    @classmethod
    def skill_schema_version(cls) -> str:
        """Schema identifier stored inside managed skill sync receipts."""

        return f"{cls.name}.agent-skill.v1"

    @classmethod
    def uri_scheme(cls) -> str:
        """RFC 3986 URI scheme for application resources (hyphens for underscores)."""

        return cls.name.replace("_", "-")

    @classmethod
    def resource_uri(cls, path: str) -> str:
        """Build an application resource URI under :meth:`uri_scheme`."""

        return f"{cls.uri_scheme()}://{path}"

    @classmethod
    def mcp_server_name(cls) -> str:
        """MCP server key registered inside local agent client configurations."""

        return cls.name

    @classmethod
    def mcp_module(cls) -> str:
        """Python module launched by the MCP dev client for this application."""

        return cls.mcp_module_name or f"{cls.name}.mcp"

    @classmethod
    def gui_module(cls) -> str:
        """Python module launched with ``python -m`` when restarting the desktop GUI."""

        return cls.gui_module_name or f"{cls.name}.pyqt_gui"

    @classmethod
    def macos_bundle_identifier(cls) -> str:
        """macOS ``CFBundleIdentifier`` for installer-managed desktop app bundles."""

        return f"org.{cls.name}.desktop"

    @classmethod
    def desktop_macos_icon_path(cls) -> Path | None:
        """Filesystem path to the packaged macOS ``.icns`` application icon, if any."""

        return None

    @classmethod
    def desktop_windows_icon_path(cls) -> Path | None:
        """Filesystem path to the packaged Windows ``.ico`` application icon, if any."""

        return None

    @classmethod
    def desktop_uv_executable_variable(cls) -> str:
        """Environment variable carrying the installer-managed ``uv`` executable path."""

        return cls.environment_variable("UV_EXECUTABLE")

    @classmethod
    def desktop_restart_executable_variable(cls) -> str:
        """Environment variable carrying the stable desktop launcher for session restarts."""

        return cls.environment_variable("DESKTOP_RESTART_EXECUTABLE")

    @classmethod
    def desktop_startup_handoff_event_variable(cls) -> str:
        """Environment variable carrying the native startup handoff event name."""

        return cls.environment_variable("STARTUP_HANDOFF_EVENT")

    @classmethod
    def mcp_stable_launch_command_variable(cls) -> str:
        """Environment variable carrying the JSON-encoded stable MCP launch command."""

        return cls.environment_variable("MCP_STABLE_LAUNCH_COMMAND_JSON")

    @classmethod
    def mcp_installation_pointer_variable(cls) -> str:
        """Environment variable carrying the installer-managed desktop pointer path."""

        return cls.environment_variable("MCP_INSTALLATION_POINTER")

    @classmethod
    def github_latest_release_api_url(cls) -> str | None:
        """GitHub Releases API endpoint for latest stable release checks, if configured."""

        if not cls.github_repository:
            return None
        return f"https://api.github.com/repos/{cls.github_repository}/releases/latest"

    @classmethod
    def github_official_release_path(cls) -> str | None:
        """Trusted ``github.com`` path prefix for official release pages and installer assets."""

        if not cls.github_repository:
            return None
        return f"/{cls.github_repository}/releases/"

    @classmethod
    def ui_bridge_descriptor_file_variable(cls) -> str:
        """Environment variable carrying the exact running UI bridge descriptor file path."""

        return cls.environment_variable("UI_BRIDGE_DESCRIPTOR")

    @classmethod
    def ui_bridge_descriptor_directory_variable(cls) -> str:
        """Environment variable carrying the running UI bridge descriptor directory path."""

        return cls.environment_variable("UI_BRIDGE_DESCRIPTOR_DIR")

    @classmethod
    def ui_config_cache_file_variable(cls) -> str:
        """Environment variable carrying the optional isolated UI config cache file path."""

        return cls.environment_variable("UI_CONFIG_CACHE_FILE")

    @classmethod
    def mcp_child_environment_keys(cls) -> tuple[str, ...]:
        """Application-specific environment keys propagated into MCP child subprocesses."""

        return (
            cls.ui_bridge_descriptor_file_variable(),
            cls.ui_bridge_descriptor_directory_variable(),
            cls.ui_config_cache_file_variable(),
            cls.zmq_config.socket_root_env,
        )

    @classmethod
    def mcp_client_registration_schema_version(cls) -> str:
        """Schema identifier emitted in structured MCP client registration reports."""

        return f"{cls.name}.mcp.client-registration.v1"

    @classmethod
    def config_backup_name(cls, filename: str) -> str:
        """Backup filename created before replacing a local client configuration."""

        return f"{filename}.{cls.name}.bak"

    @classmethod
    def qualified_name(cls, suffix: str) -> str:
        """A name in the application's namespace, e.g. ``openhcs_health_check``."""

        return f"{cls.name}_{suffix}"

    @classmethod
    def environment_variable(cls, setting: str) -> str:
        """The environment variable carrying one setting, e.g. ``OPENHCS_LOG_LEVEL``."""

        return f"{cls.name.upper()}_{setting}"

    @classmethod
    def environment_value(cls, setting: str, default: str = "") -> str:
        """The stripped value of one setting's environment variable, or ``default``."""

        return os.environ.get(cls.environment_variable(setting), default).strip()

    @classmethod
    def required_environment_value(cls, setting: str) -> str:
        """The value of one setting's environment variable, which must be set and non-blank."""

        value = cls.environment_value(setting)
        if not value:
            raise ValueError(
                f"Required environment variable is missing: {cls.environment_variable(setting)}"
            )
        return value

    @classmethod
    def environment_values(cls, setting: str) -> tuple[str, ...]:
        """The comma-separated values of one setting's environment variable."""

        return tuple(
            value.strip()
            for value in cls.environment_value(setting).split(",")
            if value.strip()
        )


class FromActiveApplication(Generic[T]):
    """A class attribute read from the active application when accessed, never at import."""

    def __init__(self, read: Callable[[type[Application]], T]) -> None:
        self.read = read

    def __get__(self, instance: object, owner: type) -> T:
        return self.read(Application.active())


@dataclass(frozen=True, slots=True)
class ActiveApplicationZMQConfig(CheckoutZMQConfig):
    """The default transport: the active application's, resolved when a connection is made."""

    def resolved(self) -> CheckoutZMQConfig:
        return Application.active().zmq_config


ACTIVE_APPLICATION_ZMQ_CONFIG = ActiveApplicationZMQConfig()
