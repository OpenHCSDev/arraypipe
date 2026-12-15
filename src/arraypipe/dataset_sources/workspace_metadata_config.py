"""Kernel workspace metadata filename and default-subdirectory contract."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from arraypipe.application import Application
from polystore.metadata_writer import MetadataConfig

DEFAULT_WORKSPACE_SUBDIRECTORY: str = "."


@cache
def workspace_metadata_config() -> MetadataConfig:
    """The workspace metadata file contract; the file is named for the active application."""

    return MetadataConfig(METADATA_FILENAME=f"{Application.active().name}_metadata.json")


class MetadataWriteError(Exception):
    """Raised when a workspace metadata transaction fails."""


def get_metadata_path(dataset_root: str | Path) -> Path:
    """Return the metadata path for one dataset root."""

    return workspace_metadata_config().metadata_path(dataset_root)
