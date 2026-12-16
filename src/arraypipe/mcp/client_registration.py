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
from arraypipe.mcp import client_registration_targets as _client_registration_targets  # noqa: F401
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
from arraypipe.mcp.client_config_io import (
    HomeJsonMcpClientRegistrationMixin,
    JsonMcpClientConfigFormat,
    TomlMcpClientConfigFormat,
)
from arraypipe.mcp.client_registration_models import (
    ClaudeDesktopPlatformSemanticsABC,
    ClientConfigMutation,
    ClientRegistered,
    ConfigPathDiagnosticMixin,
)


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
