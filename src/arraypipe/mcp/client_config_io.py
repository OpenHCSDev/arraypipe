"""Atomic JSON and TOML configuration file writers for local MCP clients."""

from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Generic, TypeVar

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
        return JsonMcpClientConfigFormat.update(cls.config_path(environment), launcher)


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


@dataclass(frozen=True, slots=True)
class _ConfigFile:
    """Loaded client config file contents plus original bytes when pre-existing."""

    source: str = ""
    original: bytes | None = None

    def write_mutation(
        self,
        path: Path,
        rendered: str,
        *,
        message: str,
    ) -> ClientConfigMutation:
        if self.original is None:
            _atomic_config_create(path, rendered)
            return ClientConfigMutation.recorded(
                status=ClientRegistered,
                path=path,
                backup_path=None,
                message=message,
            )
        backup_path = _atomic_config_replace(path, rendered, original=self.original)
        return ClientConfigMutation.recorded(
            status=ClientUpdated,
            path=path,
            backup_path=backup_path,
            message=message,
        )


def _read_config(path: Path) -> _ConfigFile:
    if not path.exists():
        return _ConfigFile()
    original = path.read_bytes()
    try:
        return _ConfigFile(source=original.decode("utf-8"), original=original)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{path} is not valid UTF-8; it was left unchanged."
        ) from exc


_ConfigDocumentT = TypeVar("_ConfigDocumentT", bound=MutableMapping[str, object])


class McpClientConfigFormat(ABC, Generic[_ConfigDocumentT]):
    """Template for reading, updating, and atomically writing one MCP client config format."""

    servers_key: ClassVar[str]

    @classmethod
    @abstractmethod
    def _parse_document(cls, path: Path, source: str) -> _ConfigDocumentT: ...

    @classmethod
    @abstractmethod
    def _ensure_servers_mapping(
        cls, path: Path, document: _ConfigDocumentT
    ) -> MutableMapping[str, object]: ...

    @classmethod
    @abstractmethod
    def _server_matches(cls, existing: object, launcher: McpLauncherSpec) -> bool: ...

    @classmethod
    @abstractmethod
    def _build_server_entry(
        cls, servers: MutableMapping[str, object], launcher: McpLauncherSpec
    ) -> object: ...

    @classmethod
    @abstractmethod
    def _dump_document(cls, document: _ConfigDocumentT) -> str: ...

    @classmethod
    @abstractmethod
    def _unchanged_message(cls, display_name: str) -> str: ...

    @classmethod
    @abstractmethod
    def _registered_message(cls, display_name: str) -> str: ...

    @classmethod
    def update(cls, path: Path, launcher: McpLauncherSpec) -> ClientConfigMutation:
        app = Application.active()
        server_name = app.mcp_server_name()
        config_file = _read_config(path)
        document = cls._parse_document(path, config_file.source)
        servers = cls._ensure_servers_mapping(path, document)
        if cls._server_matches(servers.get(server_name), launcher):
            return ClientConfigMutation.unchanged(
                path,
                cls._unchanged_message(app.display_name),
            )
        servers[server_name] = cls._build_server_entry(servers, launcher)
        return config_file.write_mutation(
            path,
            cls._dump_document(document),
            message=cls._registered_message(app.display_name),
        )


class TomlMcpClientConfigFormat(McpClientConfigFormat[tomlkit.TOMLDocument]):
    """Shared ChatGPT desktop and Codex TOML MCP configuration format."""

    servers_key = "mcp_servers"

    @classmethod
    def _parse_document(cls, path: Path, source: str) -> tomlkit.TOMLDocument:
        try:
            return tomlkit.parse(source)
        except Exception as exc:
            raise ValueError(
                f"{path} is not valid TOML; it was left unchanged: {exc}"
            ) from exc

    @classmethod
    def _ensure_servers_mapping(
        cls, path: Path, document: tomlkit.TOMLDocument
    ) -> MutableMapping[str, object]:
        servers = document.get(cls.servers_key)
        if servers is None:
            servers = tomlkit.table()
            document[cls.servers_key] = servers
            return servers
        if not isinstance(servers, MutableMapping):
            raise ValueError(
                f"{path} has a non-table {cls.servers_key} value; it was left unchanged."
            )
        return servers

    @classmethod
    def _server_matches(cls, existing: object, launcher: McpLauncherSpec) -> bool:
        if not isinstance(existing, Mapping):
            return False
        expected = launcher.stdio_server_entry()
        return dict(existing) == expected and isinstance(existing.get("args"), list)

    @classmethod
    def _build_server_entry(
        cls, servers: MutableMapping[str, object], launcher: McpLauncherSpec
    ) -> object:
        server = (
            tomlkit.inline_table()
            if isinstance(servers, InlineTable)
            else tomlkit.table()
        )
        server.add("command", launcher.command)
        server.add("args", list(launcher.arguments))
        return server

    @classmethod
    def _dump_document(cls, document: tomlkit.TOMLDocument) -> str:
        return tomlkit.dumps(document)

    @classmethod
    def _unchanged_message(cls, display_name: str) -> str:
        return f"{display_name} is already registered with ChatGPT desktop and Codex."

    @classmethod
    def _registered_message(cls, display_name: str) -> str:
        return (
            f"Registered {display_name} in the shared ChatGPT desktop and Codex "
            "MCP configuration."
        )


class JsonMcpClientConfigFormat(McpClientConfigFormat[dict[str, object]]):
    """Strict JSON MCP client configuration format."""

    servers_key = "mcpServers"

    @classmethod
    def _parse_document(cls, path: Path, source: str) -> dict[str, object]:
        try:
            document = json.loads(source) if source else {}
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path} is not valid JSON; it was left unchanged: {exc}"
            ) from exc
        if not isinstance(document, dict):
            raise ValueError(
                f"{path} must contain a JSON object; it was left unchanged."
            )
        return document

    @classmethod
    def _ensure_servers_mapping(
        cls, path: Path, document: dict[str, object]
    ) -> MutableMapping[str, object]:
        servers = document.get(cls.servers_key)
        if servers is None:
            servers = {}
            document[cls.servers_key] = servers
            return servers
        if not isinstance(servers, dict):
            raise ValueError(
                f"{path} has a non-object {cls.servers_key} value; it was left unchanged."
            )
        return servers

    @classmethod
    def _server_matches(cls, existing: object, launcher: McpLauncherSpec) -> bool:
        return existing == launcher.stdio_server_entry()

    @classmethod
    def _build_server_entry(
        cls, servers: MutableMapping[str, object], launcher: McpLauncherSpec
    ) -> object:
        del servers
        return launcher.stdio_server_entry()

    @classmethod
    def _dump_document(cls, document: dict[str, object]) -> str:
        return f"{json.dumps(document, indent=2, ensure_ascii=False)}\n"

    @classmethod
    def _unchanged_message(cls, display_name: str) -> str:
        return f"{display_name} is already registered with this client."

    @classmethod
    def _registered_message(cls, display_name: str) -> str:
        return f"Registered {display_name} in the client's MCP configuration."
