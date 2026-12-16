"""Register the active application's MCP server with local agent clients.

The native installers provide one stable launcher command. This module projects
that command into each detected client's local configuration surface without
exposing the installer's versioned environment layout.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from arraypipe.application import Application
from arraypipe.mcp.client_registration_models import (
    ClientRegistrationEnvironment,
    ClientRegistrationReport,
    ClientRegistrationResult,
    ClientSkillSyncResult,
    McpClientRegistrationTarget,
    McpLauncherSpec,
)
from pathlib import Path
from formbridge.runtime_platform import MacOSRuntimePlatform, WindowsRuntimePlatform
from arraypipe.mcp.client_registration_models import (
    ClaudeDesktopPlatformSemanticsABC,
    ClientConfigMutation,
    ClientRegistered,
    ConfigPathDiagnosticMixin,
)
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar
import tomlkit
from tomlkit.items import InlineTable
from arraypipe.mcp.client_registration_models import (
    ClientUpdated,
)


_CONFIG_MODE = 0o600


class HomeJsonMcpClientRegistrationMixin(ConfigPathDiagnosticMixin):
    """Shared leaf hooks for documented home-relative strict JSON clients."""

    config_relative_path: ClassVar[Path]
    executable_candidates: ClassVar[tuple[str, ...]]

    def config_path(self) -> Path:
        return self.environment.home / self.config_relative_path

    def register(
        self,
        launcher: McpLauncherSpec,
    ) -> ClientConfigMutation:
        return JsonMcpClientConfigFormat.update(self.config_path(), launcher)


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



class WindowsClaudeDesktopPlatformSemantics(ClaudeDesktopPlatformSemanticsABC):
    """Claude Desktop configuration and installation paths on Windows."""

    value_type = WindowsRuntimePlatform

    def config_path(self) -> Path:
        app_data = self.environment.environ.get("APPDATA")
        if app_data:
            return Path(app_data) / "Claude" / "claude_desktop_config.json"
        return (
            self.environment.home
            / "AppData"
            / "Roaming"
            / "Claude"
            / "claude_desktop_config.json"
        )

    def installation_paths(self) -> tuple[Path, ...]:
        candidates: list[Path] = []
        local_app_data = self.environment.environ.get("LOCALAPPDATA")
        if local_app_data:
            local_root = Path(local_app_data)
            candidates.extend(
                (
                    local_root / "AnthropicClaude" / "Claude.exe",
                    local_root / "Programs" / "Claude" / "Claude.exe",
                )
            )
        program_files = self.environment.environ.get("PROGRAMFILES")
        if program_files:
            candidates.append(Path(program_files) / "Claude" / "Claude.exe")
        program_files_x86 = self.environment.environ.get("PROGRAMFILES(X86)")
        if program_files_x86:
            candidates.append(Path(program_files_x86) / "Claude" / "Claude.exe")
        return tuple(candidates)

    def desktop_app_installed(self) -> bool:
        if super().desktop_app_installed():
            return True
        local_app_data = self.environment.environ.get("LOCALAPPDATA")
        if not local_app_data:
            return False
        packages_root = Path(local_app_data) / "Packages"
        return packages_root.is_dir() and any(
            package_path.is_dir() for package_path in packages_root.glob("Claude_*")
        )


class MacOSClaudeDesktopPlatformSemantics(ClaudeDesktopPlatformSemanticsABC):
    """Claude Desktop configuration and installation paths on macOS."""

    value_type = MacOSRuntimePlatform

    def config_path(self) -> Path:
        return (
            self.environment.home
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude_desktop_config.json"
        )

    def installation_paths(self) -> tuple[Path, ...]:
        return (
            Path("/Applications/Claude.app"),
            self.environment.home / "Applications" / "Claude.app",
        )


class CodexClientRegistrationTarget(ConfigPathDiagnosticMixin):
    """ChatGPT desktop and Codex shared TOML configuration."""

    target_id = "codex"
    display_name = "ChatGPT desktop and OpenAI Codex"
    executable_candidates = ("codex",)

    def skill_directory(self) -> Path:
        """Codex's documented per-user discovery is separate from CODEX_HOME."""
        return self.environment.home / ".agents" / "skills"

    def alternate_skill_directories(self) -> tuple[Path, ...]:
        return (self.config_path().parent / "skills",)

    def config_path(self) -> Path:
        """Return the shared ChatGPT desktop and Codex configuration path."""
        configured_home = self.environment.environ.get("CODEX_HOME")
        codex_home = (
            Path(configured_home).expanduser()
            if configured_home
            else self.environment.home / ".codex"
        )
        return codex_home / "config.toml"

    def register(
        self,
        launcher: McpLauncherSpec,
    ) -> ClientConfigMutation:
        return TomlMcpClientConfigFormat.update(self.config_path(), launcher)


class ClaudeDesktopClientRegistrationTarget(ConfigPathDiagnosticMixin):
    """Claude Desktop strict JSON configuration."""

    target_id = "claude-desktop"
    display_name = "Claude Desktop"

    def _platform_semantics(self) -> ClaudeDesktopPlatformSemanticsABC | None:
        semantics = ClaudeDesktopPlatformSemanticsABC.strategy_types_for_nominal_type(
            self.environment.platform
        )
        return semantics[0](self.environment) if semantics else None

    def config_path(self) -> Path | None:
        """Return the documented per-user Claude Desktop configuration."""
        semantics = self._platform_semantics()
        return None if semantics is None else semantics.config_path()

    def installation_paths(self) -> tuple[Path, ...]:
        """Return stable desktop-app paths, never Claude Code CLI paths."""
        semantics = self._platform_semantics()
        return () if semantics is None else semantics.installation_paths()

    def desktop_app_installed(self) -> bool:
        """Detect a desktop app, including the documented Windows MSIX form."""
        semantics = self._platform_semantics()
        return False if semantics is None else semantics.desktop_app_installed()

    def detected(self) -> bool:
        config_path = self.config_path()
        return (
            config_path is not None and config_path.exists()
        ) or self.desktop_app_installed()

    def register(
        self,
        launcher: McpLauncherSpec,
    ) -> ClientConfigMutation:
        config_path = self.config_path()
        if config_path is None:
            raise RuntimeError(
                "Claude Desktop local MCP configuration is supported on "
                "Windows and macOS."
            )
        return JsonMcpClientConfigFormat.update(config_path, launcher)


class CursorClientRegistrationTarget(HomeJsonMcpClientRegistrationMixin):
    """Cursor's documented per-user strict JSON MCP configuration."""

    target_id = "cursor"
    display_name = "Cursor"
    config_relative_path = Path(".cursor/mcp.json")
    executable_candidates = ("cursor", "Cursor")


class GeminiCliClientRegistrationTarget(HomeJsonMcpClientRegistrationMixin):
    """Gemini CLI's documented user settings MCP configuration."""

    target_id = "gemini-cli"
    display_name = "Gemini CLI"
    config_relative_path = Path(".gemini/settings.json")
    executable_candidates = ("gemini",)


class WindsurfClientRegistrationTarget(HomeJsonMcpClientRegistrationMixin):
    """Windsurf Cascade's documented per-user MCP configuration."""

    target_id = "windsurf"
    display_name = "Windsurf"
    config_relative_path = Path(".codeium/windsurf/mcp_config.json")
    executable_candidates = ("windsurf", "Windsurf")


class VsCodeClientRegistrationTarget(McpClientRegistrationTarget):
    """VS Code user-profile registration through its public CLI contract."""

    target_id = "vscode"
    display_name = "Visual Studio Code"
    executable_candidates = ("code", "code-insiders")

    def executable(self) -> str | None:
        return self.environment.executable(self.executable_candidates)

    def detected(self) -> bool:
        return self.executable() is not None

    def register(
        self,
        launcher: McpLauncherSpec,
    ) -> ClientConfigMutation:
        executable = self.executable()
        if executable is None:
            raise RuntimeError("No usable VS Code command-line executable was found.")
        app = Application.active()
        server_definition = {
            "name": app.mcp_server_name(),
            **launcher.stdio_server_entry(),
        }
        completed = self.environment.process_runner(
            [
                executable,
                "--add-mcp",
                json.dumps(server_definition, separators=(",", ":")),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"VS Code --add-mcp exited with {completed.returncode}{suffix}"
            )
        return ClientConfigMutation(
            status=ClientRegistered,
            config_path=None,
            backup_path=None,
            message=f"Registered {app.display_name} through {executable} --add-mcp.",
        )



def register_mcp_clients(
    launcher: McpLauncherSpec,
    *,
    required_target_ids: Sequence[str] = (),
    register_detected: bool = False,
    sync_client_skills: bool = False,
    environment: ClientRegistrationEnvironment | None = None,
) -> ClientRegistrationReport:
    """Register required and detected clients through their nominal owners."""
    host = environment or ClientRegistrationEnvironment.current()
    results: list[ClientRegistrationResult] = []
    attempted_ids: set[str] = set()

    for target_id in dict.fromkeys(required_target_ids):
        attempted_ids.add(target_id)
        target_cls = McpClientRegistrationTarget.target_for_id(target_id)
        if target_cls is None:
            results.append(
                ClientRegistrationResult.failure(
                    target_id=target_id,
                    display_name=target_id,
                    required=True,
                    detected=False,
                    message=f"Unknown MCP client target: {target_id}",
                )
            )
            continue
        target = target_cls(host)
        detected = False
        try:
            detected = target.detected()
            mutation = target.register(launcher)
            results.append(
                ClientRegistrationResult.from_mutation(
                    target_cls,
                    mutation,
                    required=True,
                    detected=detected,
                )
            )
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, LookupError) as exc:
            results.append(
                ClientRegistrationResult.failure(
                    target_id=target_cls.require_target_id(),
                    display_name=target_cls.display_name,
                    required=True,
                    detected=detected,
                    config_path=target.diagnostic_config_path(),
                    message=str(exc),
                )
            )

    if register_detected:
        for target_cls in McpClientRegistrationTarget.registered_targets():
            target_id = target_cls.require_target_id()
            if target_id in attempted_ids:
                continue
            target = target_cls(host)
            try:
                detected = target.detected()
            except (OSError, ValueError, TypeError, RuntimeError, KeyError, LookupError) as exc:
                results.append(
                    ClientRegistrationResult.failure(
                        target_id=target_id,
                        display_name=target_cls.display_name,
                        required=False,
                        detected=False,
                        config_path=target.diagnostic_config_path(),
                        message=f"Client detection failed: {exc}",
                    )
                )
                continue
            if not detected:
                continue
            try:
                mutation = target.register(launcher)
                results.append(
                    ClientRegistrationResult.from_mutation(
                        target_cls,
                        mutation,
                        required=False,
                        detected=True,
                    )
                )
            except (OSError, ValueError, TypeError, RuntimeError, KeyError, LookupError) as exc:
                results.append(
                    ClientRegistrationResult.failure(
                        target_id=target_id,
                        display_name=target_cls.display_name,
                        required=False,
                        detected=True,
                        config_path=target.diagnostic_config_path(),
                        message=str(exc),
                    )
                )

    skill_results: list[ClientSkillSyncResult] = []
    if sync_client_skills:
        for result in results:
            skill_result = result.status.synchronize_skills_for(result, host)
            if skill_result is not None:
                skill_results.append(skill_result)
    return ClientRegistrationReport.from_results(results, skill_results)


def refresh_managed_client_skills(
    *,
    environment: ClientRegistrationEnvironment | None = None,
) -> tuple[ClientSkillSyncResult, ...]:
    """Refresh existing receipt-enrolled copies; never enrol a new client."""
    host = environment or ClientRegistrationEnvironment.current()
    results: list[ClientSkillSyncResult] = []
    for target_cls in McpClientRegistrationTarget.registered_targets():
        result = target_cls(host).synchronise_skills(managed_only=True)
        if result is not None:
            results.append(result)
    return tuple(results)


def _arguments_from_json(value: str) -> tuple[str, ...]:
    try:
        arguments = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON array: {exc}") from exc
    if not isinstance(arguments, list) or not all(
        isinstance(argument, str) for argument in arguments
    ):
        raise argparse.ArgumentTypeError("--args-json must be a JSON array of strings")
    return tuple(arguments)


def _parser() -> argparse.ArgumentParser:
    display_name = Application.active().display_name
    parser = argparse.ArgumentParser(
        description=f"Register the installed {display_name} MCP server with local clients."
    )
    parser.add_argument(
        "--command",
        required=True,
        help=f"Absolute path to the installer's stable {display_name} MCP launcher.",
    )
    launcher_arguments = parser.add_mutually_exclusive_group()
    launcher_arguments.add_argument(
        "--args-json",
        type=_arguments_from_json,
        default=None,
        help="JSON array of arguments passed to the stable launcher.",
    )
    launcher_arguments.add_argument(
        "--launcher-argument",
        action="append",
        default=None,
        help=(
            "One argument passed to the stable launcher; may be repeated. "
            "Use --launcher-argument=VALUE when VALUE begins with a dash."
        ),
    )
    parser.add_argument(
        "--register",
        action="append",
        default=[],
        metavar="TARGET",
        help="Required client target ID; may be repeated.",
    )
    parser.add_argument(
        "--register-detected",
        action="store_true",
        help="Also register clients detected on this host.",
    )
    parser.add_argument(
        "--sync-skills",
        action="store_true",
        help="Also install/update packaged skills for clients with documented support.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured installer-facing JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the native-installer-facing client registration command."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    if not arguments.register and not arguments.register_detected:
        parser.error("request at least one --register target or --register-detected")
    try:
        launcher = McpLauncherSpec(
            command=arguments.command,
            arguments=(
                arguments.args_json
                if arguments.args_json is not None
                else tuple(arguments.launcher_argument or ())
            ),
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    report = register_mcp_clients(
        launcher,
        required_target_ids=arguments.register,
        register_detected=arguments.register_detected,
        sync_client_skills=arguments.sync_skills,
    )
    payload = report.as_dict()
    if arguments.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        for result in report.results:
            print(
                f"{result.display_name}: {result.status.name} - {result.message}",
                file=result.status.report_stream(),
            )
        for result in report.skill_sync:
            result.print_cli_summary()
    return 0 if report.required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
