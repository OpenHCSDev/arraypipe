"""Domainless Qt logging and progress UI configuration declarations."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, make_dataclass, replace
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Generic, Self, TypeVar

from formbridge.bridge.server import UiBridgeServerConfig
from formbridge.services.system_monitor_config import PerformanceMonitorConfig
from formbridge.strategies.preview_formatting import FormattingConfig
from pyqt_reactive.qt_types import QtKeySequenceText
from python_introspect import (
    EnvironmentVariable,
    overlay_dataclass_from_environment,
    validate_annotated_dataclass,
)
from zmqruntime.config import (
    NonBlankString,
    PositiveFloat,
    PositiveInteger,
    SocketPort,
    TransportMode,
)
from zmqruntime.transport import get_default_transport_mode

from arraypipe.application import Application, FromActiveApplication
from arraypipe.config.config_cache import (
    ConfigCacheSpec,
    load_config_sync,
    save_config_sync,
)
from arraypipe.config.config_document import project_config_dataclass_field
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig

class UIConfigCacheEnvironment:
    """Own the optional process-local UI configuration persistence boundary."""

    cache_file_path_key = FromActiveApplication(
        lambda app: app.ui_config_cache_file_variable()
    )

    @classmethod
    def child_process_environment_keys(cls) -> tuple[str, ...]:
        """Preserve the same configuration authority in child processes."""

        return (cls.cache_file_path_key,)

    @classmethod
    def cache_file_path(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> Path | None:
        """Resolve an explicitly isolated cache file, when one is declared."""

        key = cls.cache_file_path_key
        values = os.environ if environment is None else environment
        raw_path = values.get(key)
        if raw_path is None:
            return None
        normalized = raw_path.strip()
        if not normalized:
            raise ValueError(f"{key} cannot be empty.")
        cache_file = Path(normalized).expanduser()
        if not cache_file.is_absolute():
            raise ValueError(f"{key} must be an absolute path.")
        return cache_file.resolve(strict=False)


logger = logging.getLogger(__name__)


class GuiLogLevel(str, Enum):
    """Closed logging-level axis exposed by the desktop configuration UI."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
    SILENT = "SILENT"

    @property
    def logging_level(self) -> int:
        """The stdlib level; ``SILENT`` is one above ``CRITICAL``."""
        return getattr(logging, self.value, logging.CRITICAL + 1)

    @property
    def emits_records(self) -> bool:
        """Whether any record reaches a handler at this level."""
        return self.logging_level <= logging.CRITICAL

    @classmethod
    def choices(cls) -> tuple[str, ...]:
        return tuple(level.value for level in cls)

    @classmethod
    def from_text(cls, value: str) -> GuiLogLevel:
        try:
            return cls(value.upper())
        except ValueError as error:
            raise ValueError(f"Unsupported GUI log level: {value}") from error


@dataclass(frozen=True)
class LoggingConfig:
    """Process logging declaration consumed by the GUI logging lifecycle."""

    level: GuiLogLevel = GuiLogLevel.INFO
    """Minimum severity emitted by the application and its root logging handlers.

    ``SILENT`` suppresses ordinary records without disabling exception handling.
    The threshold applies to both enabled destinations.
    """

    log_directory: Path | None = None
    """Directory for timestamped GUI log files.

    ``None`` uses the platform application data directory. The directory is only
    created when file logging is enabled and the logging lifecycle starts.
    """

    enable_console_logging: bool = True
    """Emit records at or above ``level`` to the terminal that launched the GUI."""

    enable_file_logging: bool = True
    """Emit records at or above ``level`` to a rotating timestamped GUI log file."""

    max_file_size_mb: PositiveInteger = 10
    """Maximum megabytes written to the active GUI log before rotation."""

    backup_count: PositiveInteger = 5
    """Number of older rotated files retained alongside the active GUI log."""

    def resolved_log_directory(self) -> Path:
        """Resolve the declared log directory without creating it."""

        if self.log_directory is not None:
            return self.log_directory.expanduser().resolve(strict=False)
        return Application.active().xdg_paths().log_dir()

    def __post_init__(self) -> None:
        validate_annotated_dataclass(self)


@dataclass(frozen=True)
class ProgressUIConfig:
    """Configuration for progress UI update coalescing."""

    update_fps: PositiveFloat = 30.0
    """Maximum progress UI update rate in frames per second.

    Background threads set a dirty flag on each progress message;
    a QTimer fires at this rate and performs the actual UI update.
    Higher values give smoother progress display but use more CPU.
    """

    @property
    def update_interval_ms(self) -> int:
        """Timer interval in milliseconds derived from update_fps."""
        return max(1, int(1000.0 / self.update_fps))

    def __post_init__(self) -> None:
        validate_annotated_dataclass(self)


@dataclass(frozen=True)
class BaseShortcutConfig:
    """Domainless application-wide key sequences for ArrayPipe desktop apps.

    Concrete actions and their descriptions are owned by the main-window
    ``QAction`` declarations. Applications subclass this dataclass to add
    domain-specific window shortcuts.
    """

    time_travel_back: QtKeySequenceText = "Ctrl+Z"
    """Step back in ObjectState history."""

    time_travel_forward: QtKeySequenceText = "Ctrl+Y"
    """Step forward in ObjectState history."""

    time_travel_to_head: QtKeySequenceText = "Ctrl+Shift+Y"
    """Return to the current ObjectState history head."""

    show_dataset_manager: QtKeySequenceText = "Ctrl+P"
    """Show the Dataset Manager."""

    show_pipeline_editor: QtKeySequenceText = "Ctrl+E"
    """Show the Pipeline Editor."""

    show_log_viewer: QtKeySequenceText = "Ctrl+L"
    """Show the Log Viewer."""

    show_zmq_server_manager: QtKeySequenceText = "Ctrl+M"
    """Show the ZMQ Server Manager."""

    show_configuration: QtKeySequenceText = "Ctrl+G"
    """Show the global configuration window."""

    show_help: QtKeySequenceText = "F1"
    """Show the application knowledge base."""

    quit_app: QtKeySequenceText = "Ctrl+Q"
    """Quit the desktop application."""

    def __post_init__(self) -> None:
        validate_annotated_dataclass(self)


@lru_cache(maxsize=None)
def _ui_bridge_server_environment_type(
    config_type: type[ArrayPipeUiBridgeServerConfig],
    application: type[Application],
) -> type[ArrayPipeUiBridgeServerConfig]:
    """Build the environment-bound server config overlay for one application."""
    return make_dataclass(
        f"{application.__name__}{config_type.__name__}Environment",
        [
            (
                "host",
                Annotated[
                    NonBlankString,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_HOST")
                    ),
                ],
                "127.0.0.1",
            ),
            (
                "port",
                Annotated[
                    SocketPort | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_PORT")
                    ),
                ],
                7888,
            ),
            (
                "transport_mode",
                Annotated[
                    TransportMode | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_TRANSPORT_MODE")
                    ),
                ],
                field(default_factory=get_default_transport_mode),
            ),
            (
                "enabled",
                Annotated[
                    bool,
                    EnvironmentVariable(
                        application.environment_variable("ENABLE_UI_BRIDGE")
                    ),
                ],
                True,
            ),
            (
                "descriptor_directory_path",
                Annotated[
                    Path | None,
                    EnvironmentVariable(
                        application.ui_bridge_descriptor_directory_variable(),
                        clear_on_empty=True,
                    ),
                ],
                None,
            ),
            (
                "descriptor_file_path",
                Annotated[
                    Path | None,
                    EnvironmentVariable(
                        application.ui_bridge_descriptor_file_variable(),
                        clear_on_empty=True,
                    ),
                ],
                None,
            ),
        ],
        bases=(config_type,),
        frozen=True,
        slots=True,
    )


@dataclass(frozen=True, slots=True)
class ArrayPipeUiBridgeServerConfig(UiBridgeServerConfig):
    """Process UI bridge endpoint configuration bound to the active application."""

    port: SocketPort | None = 7888
    """UI bridge data endpoint port."""

    transport_mode: TransportMode | None = field(
        default_factory=get_default_transport_mode
    )
    """Transport for authenticated UI bridge requests and browser control."""

    enabled: bool = True
    """Start the authenticated UI bridge and publish its descriptor with the GUI."""

    @classmethod
    def from_environment(cls, base: Self | None = None) -> Self:
        resolved = cls() if base is None else base
        overlay_type = _ui_bridge_server_environment_type(cls, Application.active())
        bound = overlay_type(
            **{
                declared_field.name: getattr(resolved, declared_field.name)
                for declared_field in fields(resolved)
                if declared_field.init
            }
        )
        overlaid = overlay_dataclass_from_environment(bound)
        return replace(
            resolved,
            **{
                declared_field.name: getattr(overlaid, declared_field.name)
                for declared_field in fields(resolved)
                if declared_field.init
            },
        )


def _active_application_zmq_config() -> CheckoutZMQConfig:
    """Return the active application's declared execution transport config."""
    return Application.active().zmq_config


@dataclass(frozen=True)
class BaseUIConfig:
    """Domainless process-level policy for one ArrayPipe desktop session.

    Subclasses specialize ``shortcuts``, ``zmq``, and ``agent_bridge`` with
    their application's concrete configuration types.
    """

    check_for_updates_on_startup: bool = True
    """Check the official release service after the desktop UI becomes ready."""

    list_previews: FormattingConfig = field(default_factory=FormattingConfig)
    """Dataset Manager and Pipeline Editor row wrapping and preview detail."""

    performance_monitor: PerformanceMonitorConfig = field(
        default_factory=PerformanceMonitorConfig
    )
    """Sampling, history, and plot-rendering policy for the system performance monitor."""

    progress: ProgressUIConfig = field(default_factory=ProgressUIConfig)
    """Rate limit for coalescing background progress messages into GUI updates."""

    shortcuts: BaseShortcutConfig = field(default_factory=BaseShortcutConfig)
    """Application-wide key sequences for declared main-window actions."""

    zmq: CheckoutZMQConfig = field(default_factory=_active_application_zmq_config)
    """Execution-server transport topology, discovery deadlines, and connection policy."""

    agent_bridge: ArrayPipeUiBridgeServerConfig = field(
        default_factory=ArrayPipeUiBridgeServerConfig
    )
    """Authenticated local endpoint through which MCP clients inspect and edit the live UI."""

    logging: LoggingConfig = field(default_factory=LoggingConfig)
    """GUI-process log threshold, console/file destinations, and file rotation policy."""

    @classmethod
    def object_state_scope_id(cls) -> str:
        """Return the ObjectState scope owned by this process-global config type."""

        return f"{cls.__module__}.{cls.__qualname__}"


UIConfigT = TypeVar("UIConfigT", bound=BaseUIConfig)
ZMQConfigT = TypeVar("ZMQConfigT", bound=CheckoutZMQConfig)


@dataclass(frozen=True)
class QtGuiRuntimeContext(Generic[UIConfigT]):
    """Startup-resolved GUI runtime context shared by app and main window."""

    ui_config: UIConfigT
    pipeline_runtime: GlobalPipelineConfig = field(default_factory=GlobalPipelineConfig)

    def with_pipeline_runtime(
        self,
        pipeline_runtime: GlobalPipelineConfig,
    ) -> QtGuiRuntimeContext[UIConfigT]:
        return replace(self, pipeline_runtime=pipeline_runtime)

    def with_ui_config(
        self,
        ui_config: UIConfigT,
    ) -> QtGuiRuntimeContext[UIConfigT]:
        return replace(self, ui_config=ui_config)


def ui_config_cache_spec_for(
    ui_config_type: type[UIConfigT],
) -> ConfigCacheSpec[UIConfigT]:
    """Return the typed persistence identity for one application's UI config."""

    return ConfigCacheSpec(
        config_type=ui_config_type,
        cache_file=(
            UIConfigCacheEnvironment.cache_file_path()
            or Application.active().xdg_paths().config_file("ui_config.config")
        ),
    )


def load_cached_ui_config_sync_for(
    ui_config_type: type[UIConfigT],
    *,
    agent_bridge_type: type[UiBridgeServerConfig] = ArrayPipeUiBridgeServerConfig,
    default_factory: Callable[[], UIConfigT] | None = None,
) -> UIConfigT:
    """Load persisted UI settings and apply authoritative environment overrides."""

    cached = load_config_sync(ui_config_cache_spec_for(ui_config_type))
    if cached is not None:
        base = cached
    elif default_factory is not None:
        base = default_factory()
    else:
        base = ui_config_type(agent_bridge=agent_bridge_type.from_environment())
    return replace(
        base,
        agent_bridge=agent_bridge_type.from_environment(base.agent_bridge),
    )


def load_cached_ui_execution_endpoint_sync_for(
    ui_config_type: type[BaseUIConfig],
    zmq_config_type: type[ZMQConfigT],
) -> ZMQConfigT:
    """Project the execution endpoint directly from the persisted UI document."""

    cache_file = ui_config_cache_spec_for(ui_config_type).cache_file
    if not cache_file.exists():
        return zmq_config_type()
    try:
        return project_config_dataclass_field(
            cache_file.read_text(encoding="utf-8"),
            expected_config_type=ui_config_type,
            expected_field_type=zmq_config_type,
        )
    except (OSError, SyntaxError, LookupError, RuntimeError, TypeError, ValueError) as error:
        logger.warning(
            "Failed to project execution endpoint from %s: %s",
            cache_file,
            error,
        )
        return zmq_config_type()


def save_ui_config_sync_for(
    config: UIConfigT,
    ui_config_type: type[UIConfigT],
) -> bool:
    """Persist the exact process UI configuration."""

    return save_config_sync(config, ui_config_cache_spec_for(ui_config_type))
