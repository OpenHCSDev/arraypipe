"""XDG Base Directory Specification utilities parameterized by application name."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


def json_sha256(
    value: object,
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
    allow_nan: bool = True,
    default: Callable[[object], object] | None = None,
    hex_chars: int | None = None,
) -> str:
    """SHA-256 hex digest of JSON-serialized `value` with explicit canonicalization options."""
    encoded = json.dumps(
        value,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        separators=separators,
        allow_nan=allow_nan,
        default=default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:hex_chars]


def _fsync_directory(directory: Path) -> None:
    """Durably publish a completed atomic replace where the platform permits."""

    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    mode: int | None = None,
    fsync_parent: bool = False,
) -> None:
    """Atomically write ``payload`` to ``path`` via sibling temp file + fsync + replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
        if fsync_parent:
            _fsync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)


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
