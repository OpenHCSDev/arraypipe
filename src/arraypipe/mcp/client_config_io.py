"""Atomic JSON and TOML configuration file writers for local MCP clients."""

from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tomlkit
from tomlkit.items import InlineTable

from arraypipe.application import Application
from arraypipe.mcp.client_registration_models import (
    ClientConfigMutation,
    ClientRegistered,
    ClientRegistrationEnvironment,
    ClientUpdated,
    ConfigPathDiagnosticMixin,
    McpLauncherSpec,
)

_CONFIG_MODE = 0o600


class HomeJsonMcpClientRegistrationMixin(ConfigPathDiagnosticMixin):
    """Shared leaf hooks for documented home-relative strict JSON clients."""

    config_relative_path: ClassVar[Path]
    executable_candidates: ClassVar[tuple[str, ...]]

    @classmethod
    def config_path(cls, environment: ClientRegistrationEnvironment) -> Path:
        return environment.home / cls.config_relative_path

    @classmethod
    def register(
        cls,
        launcher: McpLauncherSpec,
        environment: ClientRegistrationEnvironment,
    ) -> ClientConfigMutation:
        return _update_json_mcp_servers(cls.config_path(environment), launcher)


def _atomic_write_bytes(path: Path, payload: bytes, *, mode: int) -> None:
    """Atomically replace one user configuration file."""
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
        os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_config_create(path: Path, rendered: str) -> None:
    """Atomically publish a new client configuration file."""
    _atomic_write_bytes(path, rendered.encode("utf-8"), mode=_CONFIG_MODE)


def _atomic_config_replace(
    path: Path,
    rendered: str,
    *,
    original: bytes,
) -> str:
    """Back up an existing config, then atomically publish its replacement."""
    mode = path.stat().st_mode & 511
    backup_path = path.with_name(Application.active().config_backup_name(path.name))
    _atomic_write_bytes(backup_path, original, mode=mode)
    _atomic_write_bytes(path, rendered.encode("utf-8"), mode=mode)
    return os.fspath(backup_path)


class _ConfigFileState(ABC):
    """Whether a client config file already exists before writing."""

    source: str

    @abstractmethod
    def write_mutation(
        self,
        path: Path,
        rendered: str,
        *,
        message: str,
    ) -> ClientConfigMutation: ...


@dataclass(frozen=True, slots=True)
class _NewConfigFile(_ConfigFileState):
    source: str = ""

    def write_mutation(
        self,
        path: Path,
        rendered: str,
        *,
        message: str,
    ) -> ClientConfigMutation:
        _atomic_config_create(path, rendered)
        return ClientConfigMutation.recorded(
            status=ClientRegistered,
            path=path,
            backup_path=None,
            message=message,
        )


@dataclass(frozen=True, slots=True)
class _ExistingConfigFile(_ConfigFileState):
    source: str
    original: bytes

    def write_mutation(
        self,
        path: Path,
        rendered: str,
        *,
        message: str,
    ) -> ClientConfigMutation:
        backup_path = _atomic_config_replace(path, rendered, original=self.original)
        return ClientConfigMutation.recorded(
            status=ClientUpdated,
            path=path,
            backup_path=backup_path,
            message=message,
        )


def _read_config(path: Path) -> _ConfigFileState:
    if not path.exists():
        return _NewConfigFile()
    original = path.read_bytes()
    try:
        return _ExistingConfigFile(source=original.decode("utf-8"), original=original)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{path} is not valid UTF-8; it was left unchanged."
        ) from exc


def _toml_server_matches(existing: object, launcher: McpLauncherSpec) -> bool:
    if not isinstance(existing, Mapping):
        return False
    expected = launcher.stdio_server_entry()
    return dict(existing) == expected and isinstance(existing.get("args"), list)


def _update_codex_toml(
    path: Path,
    launcher: McpLauncherSpec,
) -> ClientConfigMutation:
    app = Application.active()
    server_name = app.mcp_server_name()
    config_file = _read_config(path)
    try:
        document = tomlkit.parse(config_file.source)
    except Exception as exc:
        raise ValueError(
            f"{path} is not valid TOML; it was left unchanged: {exc}"
        ) from exc

    servers = document.get("mcp_servers")
    if servers is None:
        servers = tomlkit.table()
        document["mcp_servers"] = servers
    elif not isinstance(servers, Mapping):
        raise ValueError(
            f"{path} has a non-table mcp_servers value; it was left unchanged."
        )

    if _toml_server_matches(servers.get(server_name), launcher):
        return ClientConfigMutation.unchanged(
            path,
            f"{app.display_name} is already registered with ChatGPT desktop and Codex.",
        )

    server = (
        tomlkit.inline_table() if isinstance(servers, InlineTable) else tomlkit.table()
    )
    server.add("command", launcher.command)
    server.add("args", list(launcher.arguments))
    servers[server_name] = server
    return config_file.write_mutation(
        path,
        tomlkit.dumps(document),
        message=(
            f"Registered {app.display_name} in the shared ChatGPT desktop and Codex "
            "MCP configuration."
        ),
    )


def _update_json_mcp_servers(
    path: Path,
    launcher: McpLauncherSpec,
) -> ClientConfigMutation:
    app = Application.active()
    server_name = app.mcp_server_name()
    config_file = _read_config(path)
    try:
        document = json.loads(config_file.source) if config_file.source else {}
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path} is not valid JSON; it was left unchanged: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise ValueError(
            f"{path} must contain a JSON object; it was left unchanged."
        )
    servers = document.get("mcpServers")
    if servers is None:
        servers = {}
        document["mcpServers"] = servers
    elif not isinstance(servers, dict):
        raise ValueError(
            f"{path} has a non-object mcpServers value; it was left unchanged."
        )

    desired = launcher.stdio_server_entry()
    if servers.get(server_name) == desired:
        return ClientConfigMutation.unchanged(
            path,
            f"{app.display_name} is already registered with this client.",
        )

    servers[server_name] = desired
    return config_file.write_mutation(
        path,
        f"{json.dumps(document, indent=2, ensure_ascii=False)}\n",
        message=f"Registered {app.display_name} in the client's MCP configuration.",
    )
