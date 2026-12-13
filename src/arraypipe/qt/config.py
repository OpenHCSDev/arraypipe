"""Domainless Qt logging and progress UI configuration declarations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from arraypipe.application import Application
from python_introspect import validate_annotated_dataclass
from zmqruntime.config import PositiveFloat, PositiveInteger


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
