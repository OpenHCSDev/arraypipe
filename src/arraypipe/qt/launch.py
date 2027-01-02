"""Domainless PySide6 GUI launcher utilities for ArrayPipe desktop applications."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import platform
import sys
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path

from pyqt_reactive.process_signals import QtProcessSignalRelay
from pyqt_reactive.utils.window_utils import install_global_window_bounds_filter

from arraypipe.application import Application
from arraypipe.config.config_cache import load_cached_global_config_sync
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.desktop.gui_startup import GuiStartupProgressReporterABC
from arraypipe.desktop.restart_session import (
    UPDATE_SESSION_ARGUMENT,
    DesktopRestartSession,
)
from arraypipe.qt.app import ArrayPipeQtApp
from arraypipe.qt.config import BaseUIConfig, GuiLogLevel, QtGuiRuntimeContext, load_cached_ui_config_sync_for
from arraypipe.qt.services.logging_config import configure_gui_logging

DEFAULT_OPTIONAL_GUI_DEPS: dict[str, str] = {
    "pyqtgraph": "System monitor graphs",
    "psutil": "System monitoring",
}


def is_wsl() -> bool:
    """Check if running in Windows Subsystem for Linux."""
    return "microsoft" in platform.uname().release.lower()


def _setup_macos_qt_platform() -> None:
    os.environ["QT_QPA_PLATFORM"] = "cocoa"
    logging.info("macOS detected - setting QT_QPA_PLATFORM=cocoa")

    if "QT_QPA_PLATFORM_PLUGIN_PATH" in os.environ:
        return

    try:
        import PySide6

        plugin_path = Path(PySide6.__file__).parent / "Qt" / "plugins" / "platforms"
        if plugin_path.exists():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugin_path.parent)
            logging.info("Set QT_QPA_PLATFORM_PLUGIN_PATH to: %s", plugin_path.parent)
        else:
            logging.warning("PySide6 plugins directory not found at: %s", plugin_path)
    except Exception as error:
        logging.warning("Could not set QT_QPA_PLATFORM_PLUGIN_PATH: %s", error)


def _setup_linux_qt_platform() -> None:
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    if is_wsl():
        logging.info("WSL2 detected - setting QT_QPA_PLATFORM=xcb")
    else:
        logging.info("Linux detected - setting QT_QPA_PLATFORM=xcb")
    os.environ["QT_X11_NO_MITSHM"] = "1"


QT_PLATFORM_SETUP_BY_SYSTEM: dict[str, Callable[[], None]] = {
    "Darwin": _setup_macos_qt_platform,
    "Linux": _setup_linux_qt_platform,
}
"""Qt platform setup keyed by ``platform.system()``'s spelling; others use Qt's default."""


def setup_qt_platform() -> None:
    """Configure Qt platform plugin environment for macOS/Linux/WSL2/Windows."""
    if "QT_QPA_PLATFORM" in os.environ:
        logging.debug("QT_QPA_PLATFORM already set to: %s", os.environ["QT_QPA_PLATFORM"])
        return

    setup = QT_PLATFORM_SETUP_BY_SYSTEM.get(platform.system())
    if setup is None:
        logging.debug("Platform %s - using default Qt platform", platform.system())
        return
    setup()


def setup_logging(config, *, log_level=None, log_file=None):
    """Apply the canonical UI logging declaration with optional CLI overrides."""
    return configure_gui_logging(
        config,
        level_override=log_level,
        log_file_override=log_file,
    )


def build_gui_argument_parser(
    *,
    description: str | None = None,
    version_text: str | None = None,
    extra_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
) -> argparse.ArgumentParser:
    """Build standard ArrayPipe PySide6 GUI argument parser."""
    active_app = Application.active()
    resolved_description = (
        f"{active_app.display_name} PySide6 GUI"
        if description is None
        else description
    )
    resolved_version = (
        f"{active_app.display_name} PySide6 GUI {active_app.version}"
        if version_text is None
        else version_text
    )
    parser = argparse.ArgumentParser(
        description=resolved_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                          # Launch with default settings
  %(prog)s --log-level DEBUG        # Launch with debug logging
  %(prog)s --config config.json     # Launch with custom config
  %(prog)s --log-file app.log       # Launch with log file
        """,
    )
    parser.add_argument(
        "--log-level",
        choices=GuiLogLevel.choices(),
        help="Set logging level (default: INFO). Use SILENT to disable all logging.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Log file path (default: auto-generated timestamped file)",
    )
    parser.add_argument("--config", type=Path, help="Custom configuration file path")
    parser.add_argument(
        "--no-gpu", action="store_true", help="Disable GPU acceleration"
    )
    parser.add_argument("--version", action="version", version=resolved_version)
    parser.add_argument(
        UPDATE_SESSION_ARGUMENT,
        type=Path,
        help=argparse.SUPPRESS,
    )
    if extra_arguments is not None:
        extra_arguments(parser)
    return parser


def restore_desktop_restart_session(app, args: argparse.Namespace) -> None:
    """Restore any captured desktop restart session once the main window is ready."""
    restore_update_session = args.restore_update_session
    session = (
        DesktopRestartSession(restore_update_session)
        if restore_update_session is not None
        else DesktopRestartSession.pending()
    )
    if not session.directory.exists():
        return
    dialogs = app.main_window.service_adapter
    try:
        consumed_session = session.consume()
    except Exception as error:  # noqa: BLE001 - Qt presentation boundary
        logging.exception("Failed to restore the saved restart session")
        session.present_restore_failure(dialogs, error)
        return
    try:
        restore_outcome = consumed_session.restore(app.main_window)
    except Exception as error:  # noqa: BLE001 - UI recovery boundary
        logging.exception("Failed to restore the saved restart session")
        consumed_session.present_restore_failure(dialogs, error)
    else:
        restore_outcome.present(dialogs)


def load_configuration(config_path: Path | None = None) -> GlobalPipelineConfig:
    """Load cached or default GlobalPipelineConfig."""
    try:
        if config_path and config_path.exists():
            logging.info("Loading custom configuration from: %s", config_path)
            return GlobalPipelineConfig()
        return load_cached_global_config_sync()
    except (OSError, SyntaxError, LookupError, RuntimeError, TypeError, ValueError) as error:
        logging.error("Failed to load configuration: %s", error)
        logging.info("Falling back to default configuration")
        return GlobalPipelineConfig()


def check_dependencies(
    optional_deps: Mapping[str, str] | None = None,
) -> bool:
    """Verify required PySide6 dependency and log availability of optional deps."""
    missing_deps: list[str] = []
    try:
        import PySide6

        logging.debug("PySide6 version: %s", PySide6.__version__)
    except ImportError:
        missing_deps.append("PySide6")

    resolved_optional = (
        DEFAULT_OPTIONAL_GUI_DEPS if optional_deps is None else optional_deps
    )
    for dep, description in resolved_optional.items():
        if importlib.util.find_spec(dep) is not None:
            logging.debug("%s available for %s", dep, description)
        else:
            logging.warning("%s not available - %s may be limited", dep, description)

    if missing_deps:
        logging.error("Missing required dependencies: %s", ", ".join(missing_deps))
        return False
    return True


def _load_default_ui_config() -> BaseUIConfig:
    return load_cached_ui_config_sync_for(BaseUIConfig)


def launch_arraypipe_gui(
    *,
    app_class: type[ArrayPipeQtApp] = ArrayPipeQtApp,
    load_ui_config: Callable[[], BaseUIConfig] = _load_default_ui_config,
    arguments: argparse.Namespace | None = None,
    description: str | None = None,
    extra_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
    optional_deps: Mapping[str, str] | None = None,
    enable_cpu_only_mode: Callable[[], None] | None = None,
    cpu_only_mode: Callable[[], bool] | None = None,
    on_main_window_ready: Callable[[ArrayPipeQtApp, argparse.Namespace], None] | None = None,
    startup_progress: GuiStartupProgressReporterABC | None = None,
) -> int:
    """Run an ArrayPipe PySide6 desktop application lifecycle."""
    active_app = Application.active()
    app_name = active_app.display_name
    args = (
        build_gui_argument_parser(
            description=description,
            extra_arguments=extra_arguments,
        ).parse_args()
        if arguments is None
        else arguments
    )

    if args.no_gpu and enable_cpu_only_mode is not None:
        enable_cpu_only_mode()

    setup_qt_platform()

    try:
        if not check_dependencies(optional_deps):
            logging.error("Dependency check failed")
            if startup_progress is not None:
                startup_progress.fail(
                    f"{app_name} is missing a required desktop dependency.",
                    f"Install {app_name} with the 'gui' extra and try again.",
                )
            return 1

        ui_config = load_ui_config()
        log_file = setup_logging(
            ui_config.logging,
            log_level=args.log_level,
            log_file=args.log_file,
        )
        logging.info("Starting %s PySide6 GUI...", app_name)
        logging.info("Python version: %s", sys.version)
        logging.info("Platform: %s", sys.platform)
        if log_file is not None:
            logging.info("Log file: %s", log_file)

        config = load_configuration(args.config)
        runtime_context = QtGuiRuntimeContext(
            ui_config,
            pipeline_runtime=config,
        )

        if cpu_only_mode is not None and cpu_only_mode():
            logging.info("CPU-only execution enabled")

        logging.info("Initializing PySide6 application...")
        app = app_class(sys.argv, runtime_context=runtime_context)
        process_signal_relay = QtProcessSignalRelay(app)
        install_global_window_bounds_filter(app)

        def _main_window_ready() -> None:
            restore_desktop_restart_session(app, args)
            if on_main_window_ready is not None:
                on_main_window_ready(app, args)
            if startup_progress is not None:
                startup_progress.ready()

        def _main_window_failed(error: BaseException) -> None:
            if startup_progress is not None:
                startup_progress.fail(
                    f"{app_name} could not build its main window.",
                    f"{type(error).__name__}: {error}\n\n{traceback.format_exc()}",
                )

        logging.info("Starting application event loop...")
        try:
            exit_code = app.run(
                on_main_window_ready=_main_window_ready,
                on_startup_failure=_main_window_failed,
            )
        finally:
            process_signal_relay.close()

        logging.info("Application exited with code: %s", exit_code)
        return exit_code

    except KeyboardInterrupt:
        logging.info("Application interrupted by user")
        if startup_progress is not None:
            startup_progress.ready()
        return 130

    except Exception as error:
        logging.critical("Unexpected error: %s", error, exc_info=True)
        if startup_progress is not None:
            startup_progress.fail(
                f"{app_name} could not start.",
                traceback.format_exc(),
            )
        return 1
