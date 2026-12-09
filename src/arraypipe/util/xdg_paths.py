"""XDG Base Directory Specification utilities parameterized by application name."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class XdgAppPaths:
    """Standardized XDG data, cache, config, and log paths for one application."""

    app_name: str

    def data_dir(self, *, create: bool = True) -> Path:
        data_home = Path(
            os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")
        )
        directory = data_home / self.app_name
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        return directory

    def cache_dir(self) -> Path:
        directory = self.data_dir() / "cache"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def config_dir(self) -> Path:
        directory = self.data_dir() / "config"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def log_dir(self, *, create: bool = True) -> Path:
        return self.data_dir(create=create) / "logs"

    def cache_file(self, filename: str) -> Path:
        return self.cache_dir() / filename

    def config_file(self, filename: str) -> Path:
        return self.config_dir() / filename

    def data_file(self, filename: str, *, create: bool = True) -> Path:
        return self.data_dir(create=create) / filename
