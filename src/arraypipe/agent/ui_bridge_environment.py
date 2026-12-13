"""Environment declarations shared by UI bridge producers and clients."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from arraypipe.application import FromActiveApplication


class UIConfigCacheEnvironment:
    """Own the optional process-local UI configuration persistence boundary."""

    cache_file_path_key = FromActiveApplication(
        lambda app: app.environment_variable("UI_CONFIG_CACHE_FILE")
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
