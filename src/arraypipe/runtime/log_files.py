"""Unified log discovery, classification, and monitoring utilities for applications."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from formbridge.core.log_utils import LogFileInfo, LogType
from zmqruntime.execution.logs import ExecutionWorkerLogIdentity
from zmqruntime.messages import ProcessIdentity

from arraypipe.application import Application

logger = logging.getLogger(__name__)


def get_current_log_file_path() -> str:
    """Get the current log file path from the logging system."""
    try:
        root_logger = logging.getLogger()
        for handler in root_logger.handlers:
            if isinstance(handler, logging.FileHandler):
                return handler.baseFilename

        app = Application.active()
        app_logger = logging.getLogger(app.name)
        for handler in app_logger.handlers:
            if isinstance(handler, logging.FileHandler):
                return handler.baseFilename

        log_dir = app.xdg_paths().log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        return str(log_dir / f"{app.name}_subprocess_{int(time.time())}.log")

    except Exception as e:
        logger.error(f"Failed to get current log file path: {e}")
        raise RuntimeError(f"Could not determine log file path: {e}")


def discover_logs(
    base_log_path: str | None = None,
    include_main_log: bool = True,
    log_directory: Path | None = None,
) -> list[LogFileInfo]:
    """Discover application log files and return classified LogFileInfo objects."""
    discovered_logs = []
    discovered_paths = set()

    if include_main_log:
        try:
            main_log_path = get_current_log_file_path()
            main_log = Path(main_log_path)
            if main_log.exists():
                log_info = classify_log_file(main_log, base_log_path, include_main_log)
                discovered_logs.append(log_info)
                discovered_paths.add(log_info.path)
        except OSError:
            pass

    if base_log_path:
        base_path = Path(base_log_path)
        log_dir = base_path.parent
        if log_dir.exists():
            for log_file in log_dir.glob("*.log"):
                if is_relevant_log_file(log_file, base_log_path):
                    log_info = classify_log_file(
                        log_file, base_log_path, include_main_log
                    )
                    if log_info.path not in discovered_paths:
                        discovered_logs.append(log_info)
                        discovered_paths.add(log_info.path)

    elif log_directory or not base_log_path:
        if log_directory is None:
            log_directory = Application.active().xdg_paths().log_dir()

        if log_directory.exists():
            for log_file in log_directory.glob("*.log"):
                if is_application_log_file(log_file) and log_file not in discovered_paths:
                    inferred_base = (
                        infer_base_log_path(log_file)
                        if "subprocess_" in log_file.name
                        else None
                    )
                    log_info = classify_log_file(
                        log_file, inferred_base, include_main_log
                    )
                    discovered_logs.append(log_info)
                    discovered_paths.add(log_info.path)

    return discovered_logs


def classify_log_file(
    log_path: Path, base_log_path: str | None = None, include_tui_log: bool = True
) -> LogFileInfo:
    """Classify a log file and extract metadata."""
    file_name = log_path.name
    app = Application.active()

    if include_tui_log:
        try:
            tui_log_path = get_current_log_file_path()
            if log_path == Path(tui_log_path):
                return LogFileInfo(
                    log_path,
                    LogType.TUI,
                    process_identity=ProcessIdentity.current(),
                )
        except RuntimeError:
            pass

    zmq_server_prefix = app.log_file_prefix("zmq_server_port")
    if file_name.startswith(zmq_server_prefix):
        parts = (
            file_name.removeprefix(zmq_server_prefix)
            .removesuffix(".log")
            .split("_")
        )
        port = parts[0] if parts else "unknown"
        return LogFileInfo(
            log_path,
            LogType.ZMQ_SERVER,
            display_name=f"ZMQ Server (port {port})",
        )

    worker_log = ExecutionWorkerLogIdentity.from_path(log_path)
    if worker_log is not None:
        worker_id = str(worker_log.worker_pid)
        return LogFileInfo(
            log_path,
            LogType.ZMQ_WORKER,
            worker_id,
            display_name=f"ZMQ Worker {worker_id}",
        )

    extra_log_info = app.classify_extra_log_file(log_path)
    if extra_log_info is not None:
        return extra_log_info

    if base_log_path:
        base_name = Path(base_log_path).name

        if file_name == f"{base_name}.log":
            return LogFileInfo(log_path, LogType.MAIN)

        if file_name.startswith(f"{base_name}_worker_") and file_name.endswith(".log"):
            worker_part = file_name[len(f"{base_name}_worker_") : -4]
            worker_id = worker_part.split("_")[0]
            return LogFileInfo(log_path, LogType.WORKER, worker_id)

    logger.debug(f"Unrecognized log file pattern: {file_name}")
    return LogFileInfo(log_path, LogType.UNKNOWN)


def is_relevant_log_file(file_path: Path, base_log_path: str | None) -> bool:
    """Check if file is a relevant log file for monitoring."""
    if not base_log_path:
        return False

    base_name = Path(base_log_path).name
    file_name = file_path.name

    if file_name == f"{base_name}.log":
        return True

    if file_name.startswith(f"{base_name}_worker_") and file_name.endswith(".log"):
        return True

    return False


def is_application_log_file(file_path: Path) -> bool:
    """Check if a file belongs to the active application's log patterns."""
    if not file_path.name.endswith(".log"):
        return False

    file_name = file_path.name
    return any(
        file_name.startswith(pattern)
        for pattern in Application.active().log_prefixes()
    )


def infer_base_log_path(file_path: Path) -> str:
    """Infer the base log path from a subprocess log file name."""
    file_name = file_path.name

    if "_worker_" in file_name:
        base_name = file_name.split("_worker_")[0]
    else:
        base_name = file_path.stem

    return str(file_path.parent / base_name)
