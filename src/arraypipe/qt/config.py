"""Domainless Qt logging and progress UI configuration declarations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Generic, TypeVar

from formbridge.bridge.server import UiBridgeServerConfig
from formbridge.services.system_monitor_config import PerformanceMonitorConfig
from formbridge.strategies.preview_formatting import FormattingConfig
from pyqt_reactive.qt_types import QtKeySequenceText
from python_introspect import validate_annotated_dataclass
from zmqruntime.config import PositiveFloat, PositiveInteger

from arraypipe.agent.ui_bridge_environment import UIConfigCacheEnvironment
from arraypipe.application import Application
from arraypipe.config.config_cache import (
    ConfigCacheSpec,
    load_config_sync,
    save_config_sync,
)
from arraypipe.config.config_document import ConfigDocumentCodec
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig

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


@dataclass(frozen=True, slots=True)
class ArrayPipeUiBridgeServerConfig(UiBridgeServerConfig):
    """Process UI bridge endpoint configuration with an explicit enable toggle."""

    enabled: bool = True
    """Start the authenticated UI bridge and publish its descriptor with the GUI."""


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
    agent_bridge_type: type[UiBridgeServerConfig],
    default_factory: Callable[[], UIConfigT],
) -> UIConfigT:
    """Load persisted UI settings and apply authoritative environment overrides."""

    cached = load_config_sync(ui_config_cache_spec_for(ui_config_type))
    base = cached if cached is not None else default_factory()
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
        return ConfigDocumentCodec.project_dataclass_field_from_source(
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
