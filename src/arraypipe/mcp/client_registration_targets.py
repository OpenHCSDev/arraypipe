"""Concrete local MCP client registration targets."""

from __future__ import annotations

import json
from pathlib import Path

from formbridge.runtime_platform import MacOSRuntimePlatform, WindowsRuntimePlatform

from arraypipe.application import Application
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
    McpClientRegistrationTarget,
    McpLauncherSpec,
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
