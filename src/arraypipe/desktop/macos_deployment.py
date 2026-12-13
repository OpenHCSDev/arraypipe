"""macOS installer-managed desktop deployment strategy."""

from __future__ import annotations

import json
import os
import plistlib
import shlex
import shutil
from pathlib import Path

from formbridge.runtime_platform import MacOSRuntimePlatform

from arraypipe.application import Application
from arraypipe.desktop.deployment import (
    AtomicPathPublication,
    DesktopDeployment,
    DesktopDeploymentContext,
    DesktopDeploymentError,
    DesktopDeploymentReport,
    DesktopEnvironmentCandidate,
    candidate_path,
    discard_transaction_path,
    path_exists,
)
from arraypipe.util.process_environment import ProcessEnvironment


class MacOSDesktopDeployment(DesktopDeployment):
    """macOS environment launcher, app bundle, and Desktop link."""

    value_type = MacOSRuntimePlatform

    def update_candidate(
        self,
        context: DesktopDeploymentContext,
        *,
        transaction_id: str | None = None,
    ) -> DesktopEnvironmentCandidate:
        return DesktopEnvironmentCandidate.under(
            context.environment_root.parent,
            Path("bin") / "python",
            transaction_id=transaction_id,
        )

    @staticmethod
    def _launcher_script_name() -> str:
        return f"launch-{Application.active().name}.sh"

    @staticmethod
    def _bundle_executable_name() -> str:
        return f"launch-{Application.active().name}"

    @staticmethod
    def _require_icon_path() -> Path:
        active_app = Application.active()
        icon_path = active_app.desktop_macos_icon_path()
        if icon_path is None:
            raise DesktopDeploymentError(
                f"{active_app.display_name} does not declare a packaged macOS icon."
            )
        return icon_path

    @staticmethod
    def application_path(context: DesktopDeploymentContext) -> Path:
        return (
            context.home / "Applications" / f"{context.application.product_name}.app"
        )

    @classmethod
    def application_launcher_path(cls, context: DesktopDeploymentContext) -> Path:
        return (
            cls.application_path(context)
            / "Contents"
            / "MacOS"
            / cls._bundle_executable_name()
        )

    @classmethod
    def environment_launcher_source(cls, context: DesktopDeploymentContext) -> str:
        active_app = Application.active()
        process_env = ProcessEnvironment.active()
        stable_launcher = context.installation_pointer / cls._launcher_script_name()
        stable_command = json.dumps(
            [str(stable_launcher), "mcp"], separators=(",", ":")
        )
        entry_point = (
            context.environment_root / "bin" / context.application.command_entry_point
        )
        return "\n".join(
            (
                "#!/bin/bash",
                "set -euo pipefail",
                f"export {process_env.cpu_only_key}=true",
                (
                    f"export {process_env.numba_cache_key}="
                    f"{shlex.quote(str(cls.numba_cache_path()))}"
                ),
                (
                    f"export {active_app.desktop_uv_executable_variable()}="
                    f"{shlex.quote(str(context.uv_executable))}"
                ),
                (
                    f"export {active_app.desktop_restart_executable_variable()}="
                    f"{shlex.quote(str(cls.application_launcher_path(context)))}"
                ),
                (
                    f"export {active_app.mcp_stable_launch_command_variable()}="
                    f"{shlex.quote(stable_command)}"
                ),
                (
                    f"export {active_app.mcp_installation_pointer_variable()}="
                    f"{shlex.quote(str(context.installation_pointer))}"
                ),
                f'exec {shlex.quote(str(entry_point))} "$@"',
                "",
            )
        )

    @classmethod
    def _prepare_application(
        cls,
        candidate: Path,
        *,
        context: DesktopDeploymentContext,
        icon_path: Path,
    ) -> None:
        active_app = Application.active()
        executable_name = cls._bundle_executable_name()
        icon_filename = f"{context.application.product_name}.icns"
        executable_directory = candidate / "Contents" / "MacOS"
        resources_directory = candidate / "Contents" / "Resources"
        executable_directory.mkdir(parents=True)
        resources_directory.mkdir(parents=True)
        shutil.copyfile(icon_path, resources_directory / icon_filename)
        with (candidate / "Contents" / "Info.plist").open("wb") as stream:
            plistlib.dump(
                {
                    "CFBundleDisplayName": context.application.product_name,
                    "CFBundleExecutable": executable_name,
                    "CFBundleIdentifier": active_app.macos_bundle_identifier(),
                    "CFBundleIconFile": icon_filename,
                    "CFBundleName": context.application.product_name,
                    "CFBundlePackageType": "APPL",
                    "CFBundleShortVersionString": active_app.version,
                    "CFBundleVersion": active_app.version,
                },
                stream,
                sort_keys=True,
            )
        app_launcher = executable_directory / executable_name
        app_launcher.write_text(
            "\n".join(
                (
                    "#!/bin/bash",
                    "set -euo pipefail",
                    (
                        f"exec {shlex.quote(str(context.installation_pointer / cls._launcher_script_name()))} "
                        '"$@"'
                    ),
                    "",
                )
            ),
            encoding="utf-8",
        )
        app_launcher.chmod(0o755)

    def _refresh_platform(
        self,
        context: DesktopDeploymentContext,
        *,
        icon_path: Path,
    ) -> DesktopDeploymentReport:
        if context.installation_pointer.name != "current":
            raise DesktopDeploymentError(
                "The macOS installation pointer is not the current environment link."
            )
        entry_point = (
            context.environment_root / "bin" / context.application.command_entry_point
        )
        for required_path in (entry_point, icon_path):
            if not required_path.is_file():
                raise DesktopDeploymentError(
                    f"Installed desktop resource is unavailable: {required_path}"
                )

        applications_directory = context.home / "Applications"
        desktop_directory = context.home / "Desktop"
        applications_directory.mkdir(parents=True, exist_ok=True)
        desktop_directory.mkdir(parents=True, exist_ok=True)
        application_path = self.application_path(context)
        desktop_link = desktop_directory / f"{context.application.product_name}.app"
        if path_exists(desktop_link) and not desktop_link.is_symlink():
            raise DesktopDeploymentError(
                f"Refusing to replace a non-link Desktop item: {desktop_link}"
            )

        environment_launcher = context.environment_root / self._launcher_script_name()
        launcher_candidate = candidate_path(environment_launcher)
        application_candidate = candidate_path(application_path)
        desktop_candidate = candidate_path(desktop_link)
        pointer_candidate = candidate_path(context.installation_pointer)
        candidates = (
            launcher_candidate,
            application_candidate,
            desktop_candidate,
            pointer_candidate,
        )
        try:
            launcher_candidate.write_text(
                self.environment_launcher_source(context),
                encoding="utf-8",
            )
            launcher_candidate.chmod(0o755)
            self._prepare_application(
                application_candidate,
                context=context,
                icon_path=icon_path,
            )
            os.utime(application_candidate, None)
            desktop_candidate.symlink_to(application_path)
            pointer_candidate.symlink_to(context.environment_root)
            AtomicPathPublication(
                (launcher_candidate, environment_launcher),
                (application_candidate, application_path),
                (desktop_candidate, desktop_link),
                (pointer_candidate, context.installation_pointer),
            ).publish()
        finally:
            for candidate in candidates:
                discard_transaction_path(candidate)
        return DesktopDeploymentReport(
            platform=self.value_type,
            launcher_path=str(environment_launcher),
            desktop_shortcut_path=str(desktop_link),
            application_path=str(application_path),
            restart_executable=str(self.application_launcher_path(context)),
        )
