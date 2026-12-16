"""Execution progress: register server events, rebuild the runtime projection.

Progress messages arrive on the execution client's thread. Each one marks
the projection dirty; the session's main thread rebuilds it at most once per
``interval_seconds`` and publishes the result as session events.
"""
from __future__ import annotations


import logging

from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection


logger = logging.getLogger(__name__)


def execution_server_status_text(projection: ExecutionRuntimeProjection) -> str:
    """One status line summarizing the runtime projection."""

    dataset_count = len(projection.by_subject_latest)
    if dataset_count == 0:
        return "Ready"
    parts = projection.count_status_labels()
    status_text = ", ".join(parts) if parts else "idle"
    return (
        f"Server: {status_text} | "
        f"{dataset_count} datasets | avg {projection.overall_percent:.1f}%"
    )



