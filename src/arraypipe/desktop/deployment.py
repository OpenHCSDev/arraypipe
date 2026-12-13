"""Refresh installer-managed launchers, shortcuts, and application icons."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from abc import abstractmethod
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

from formbridge.runtime_platform import AgentRuntimePlatform
from packaging.utils import canonicalize_name
from python_introspect import to_jsonable

from arraypipe.application import Application
from arraypipe.mcp.client_registration import refresh_managed_client_skills
from arraypipe.mcp.client_registration_models import ClientSkillSyncResult
from arraypipe.registry import NominalTypeKeyedRegistry
from arraypipe.util.process_environment import ProcessEnvironment


class DesktopDeploymentError(RuntimeError):
    """Raised when an installer-managed desktop shell cannot be refreshed."""


@dataclass(frozen=True, slots=True)
class DesktopApplicationIdentity:
    """Brand and entry points projected from the installed distribution."""

    product_name: str
    command_entry_point: str
    gui_entry_point: str
    gui_module: str

    @classmethod
    def installed(cls) -> DesktopApplicationIdentity:
        active_app = Application.active()
        try:
            distribution_name = active_app.distribution.distribution_name()
            installed_distribution = distribution(distribution_name)
        except (LookupError, PackageNotFoundError) as exc:
            raise DesktopDeploymentError(
                f"The installed {active_app.display_name} distribution metadata "
                "is unavailable."
            ) from exc
        distribution_key = canonicalize_name(installed_distribution.metadata["Name"])
        command_entry_points = tuple(
            entry_point
            for entry_point in installed_distribution.entry_points
            if entry_point.group == "console_scripts"
            and canonicalize_name(entry_point.name) == distribution_key
        )
        gui_entry_points = tuple(
            entry_point
            for entry_point in installed_distribution.entry_points
            if entry_point.group == "gui_scripts"
        )
        if len(command_entry_points) != 1 or len(gui_entry_points) != 1:
            raise DesktopDeploymentError(
                f"The installed {active_app.display_name} distribution does not "
                "declare exactly one primary command and GUI entry point."
            )
        return cls(
            product_name=active_app.display_name,
            command_entry_point=command_entry_points[0].name,
            gui_entry_point=gui_entry_points[0].name,
            gui_module=gui_entry_points[0].module,
        )


@dataclass(frozen=True, slots=True)
class DesktopDeploymentContext:
    """Validated installed environment and installer-owned stable pointer."""

    environment_root: Path
    install_root: Path
    installation_pointer: Path
    home: Path
    uv_executable: Path
    application: DesktopApplicationIdentity

    @classmethod
    def from_runtime(
        cls,
        installation_pointer: Path,
        *,
        environment_root: Path | None = None,
        home: Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> DesktopDeploymentContext:
        """Resolve one native-installer layout from its stable pointer."""

        active_app = Application.active()
        values = os.environ if environment is None else environment
        pointer = installation_pointer.expanduser()
        if not pointer.is_absolute():
            raise DesktopDeploymentError(
                "The installer-managed desktop pointer must be an absolute path."
            )
        resolved_environment = (
            Path(sys.prefix) if environment_root is None else environment_root
        ).resolve()
        install_root = pointer.parent.resolve(strict=False)
        try:
            resolved_environment.relative_to(install_root)
        except ValueError as exc:
            raise DesktopDeploymentError(
                "The installer-managed desktop pointer does not belong to the "
                f"running {active_app.display_name} installation."
            ) from exc
        raw_uv_executable = values.get(active_app.desktop_uv_executable_variable())
        if not raw_uv_executable:
            raise DesktopDeploymentError(
                f"The native {active_app.display_name} launcher did not identify its "
                "managed uv executable. Re-run the official installer to repair this install."
            )
        uv_executable = Path(raw_uv_executable).expanduser()
        if not uv_executable.is_absolute():
            raise DesktopDeploymentError(
                "The managed uv executable path must be absolute."
            )
        return cls(
            environment_root=resolved_environment,
            install_root=install_root,
            installation_pointer=pointer,
            home=(Path.home() if home is None else home).resolve(),
            uv_executable=uv_executable.resolve(strict=False),
            application=DesktopApplicationIdentity.installed(),
        )


@dataclass(frozen=True, slots=True)
class DesktopDeploymentPaths:
    """Published paths returned by a platform's atomic desktop refresh."""

    launcher_path: Path
    desktop_shortcut_path: Path
    application_path: Path
    restart_executable: Path
    deferred_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DesktopDeploymentReport:
    """Paths refreshed by one platform's desktop deployment."""

    platform: type[AgentRuntimePlatform]
    launcher_path: str
    desktop_shortcut_path: str
    application_path: str | None
    restart_executable: str
    deferred_paths: tuple[str, ...] = ()
    skill_sync: tuple[ClientSkillSyncResult, ...] = ()
    skill_sync_error: str | None = None

    def for_report_main(self) -> None:
        """Handle report presence for main."""
        if self.skill_sync_error is not None:
            print(
                f"WARNING: managed skills were not refreshed: {self.skill_sync_error}. "
                "Desktop integration remains published.",
                file=sys.stderr,
            )


@dataclass(frozen=True, slots=True)
class DesktopEnvironmentCandidate:
    """Platform-owned paths for one unpublished managed environment."""

    root: Path
    python_executable: Path

    @classmethod
    def under(
        cls,
        parent: Path,
        python_relative_path: Path,
        *,
        transaction_id: str | None = None,
    ) -> DesktopEnvironmentCandidate:
        identifier = transaction_id or uuid4().hex[:8]
        if len(identifier) != 8 or any(
            character not in "0123456789abcdef" for character in identifier
        ):
            raise DesktopDeploymentError(
                "Desktop update transaction identifiers must be eight lowercase "
                "hexadecimal characters."
            )
        root = parent / f"env-{identifier}"
        return cls(
            root=root,
            python_executable=root / python_relative_path,
        )


@dataclass(frozen=True, slots=True)
class _Publication:
    candidate: Path
    target: Path
    backup: Path


def path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def remove_path(path: Path) -> None:
    if not path_exists(path):
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def discard_transaction_path(path: Path) -> None:
    """Best-effort cleanup that cannot invalidate a completed publication."""

    try:
        remove_path(path)
    except OSError:
        pass


class AtomicPathPublication:
    """Publish prepared launcher, shortcut and icon files as one rollback-safe unit."""

    def __init__(self, *pairs: tuple[Path, Path]) -> None:
        transaction_id = uuid4().hex
        self._publications = tuple(
            _Publication(
                candidate=candidate,
                target=target,
                backup=target.with_name(f".{target.name}.backup-{transaction_id}"),
            )
            for candidate, target in pairs
        )

    def publish(self) -> None:
        published: list[_Publication] = []
        backed_up: list[_Publication] = []
        try:
            for publication in self._publications:
                if not path_exists(publication.candidate):
                    raise DesktopDeploymentError(
                        "Desktop deployment candidate is missing: "
                        f"{publication.candidate}"
                    )
                remove_path(publication.backup)
                if path_exists(publication.target):
                    os.replace(publication.target, publication.backup)
                    backed_up.append(publication)
                os.replace(publication.candidate, publication.target)
                published.append(publication)
        except Exception:
            for publication in reversed(published):
                remove_path(publication.target)
            for publication in reversed(backed_up):
                if path_exists(publication.backup):
                    os.replace(publication.backup, publication.target)
            raise
        finally:
            for publication in self._publications:
                discard_transaction_path(publication.candidate)
        for publication in backed_up:
            discard_transaction_path(publication.backup)


def candidate_path(target: Path) -> Path:
    return target.with_name(f".{target.stem}.candidate-{uuid4().hex}{target.suffix}")


class DesktopDeployment(
    NominalTypeKeyedRegistry, registry_family=True
):
    """Launcher, shortcut and icon files installed for one platform."""

    value_type: ClassVar[type[AgentRuntimePlatform]]
    platform_modules: ClassVar[tuple[str, ...]] = (
        "arraypipe.desktop.macos_deployment",
        "arraypipe.desktop.windows_deployment",
    )

    @classmethod
    def ensure_platform_deployments_loaded(cls) -> None:
        for module_name in cls.platform_modules:
            importlib.import_module(module_name)

    @classmethod
    def current(cls) -> DesktopDeployment:
        cls.ensure_platform_deployments_loaded()
        deployments = cls.strategy_types_for_nominal_type(
            AgentRuntimePlatform.current_type()
        )
        if not deployments:
            raise DesktopDeploymentError(
                "Native desktop deployment refresh is supported only for the "
                "Windows and macOS installers."
            )
        return deployments[0]()

    @classmethod
    def numba_cache_path(cls) -> Path:
        """Return this platform's user-local compiled-code cache."""

        return ProcessEnvironment.active().numba_cache_path(cls.value_type())

    @classmethod
    def _launcher_environment(
        cls,
        context: DesktopDeploymentContext,
        *,
        stable_command: str,
        extra: tuple[tuple[str, str], ...] = (),
    ) -> tuple[tuple[str, str], ...]:
        """Shared environment assignments exported by native platform launchers."""

        active_app = Application.active()
        process_env = ProcessEnvironment.active()
        return (
            (process_env.cpu_only_key, "true"),
            (process_env.numba_cache_key, str(cls.numba_cache_path())),
            (active_app.desktop_uv_executable_variable(), str(context.uv_executable)),
            *extra,
            (active_app.mcp_stable_launch_command_variable(), stable_command),
            (
                active_app.mcp_installation_pointer_variable(),
                str(context.installation_pointer),
            ),
        )

    @abstractmethod
    def _require_icon_path(self) -> Path:
        """Return the installed platform icon asset path."""

    def refresh(
        self,
        context: DesktopDeploymentContext,
    ) -> DesktopDeploymentReport:
        """Atomically refresh the platform launcher and visual shell."""
        icon_path = self._require_icon_path()
        published = self._refresh_platform(context, icon_path=icon_path)
        return DesktopDeploymentReport(
            platform=self.value_type,
            launcher_path=str(published.launcher_path),
            desktop_shortcut_path=str(published.desktop_shortcut_path),
            application_path=str(published.application_path),
            restart_executable=str(published.restart_executable),
            deferred_paths=published.deferred_paths,
        )

    @abstractmethod
    def _refresh_platform(
        self,
        context: DesktopDeploymentContext,
        *,
        icon_path: Path,
    ) -> DesktopDeploymentPaths:
        """Platform-specific atomic refresh once the shared icon asset is verified."""

    @abstractmethod
    def update_candidate(
        self,
        context: DesktopDeploymentContext,
        *,
        transaction_id: str | None = None,
    ) -> DesktopEnvironmentCandidate:
        """Declare an unpublished environment path for one update transaction."""


def refresh_installer_managed_desktop(
    installation_pointer: Path,
    *,
    refresh_skills: bool = True,
) -> DesktopDeploymentReport:
    """Refresh the current native installation for this platform."""

    context = DesktopDeploymentContext.from_runtime(installation_pointer)
    report = DesktopDeployment.current().refresh(context)
    if refresh_skills:
        try:
            return replace(report, skill_sync=refresh_managed_client_skills())
        except (OSError, ValueError, TypeError, RuntimeError, ImportError, KeyError) as exc:
            return replace(report, skill_sync_error=str(exc))
    return report


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    active_app = Application.active()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--installation-pointer",
        type=Path,
        default=None,
        help=(
            "Absolute native-installer pointer. Defaults to the pointer exported "
            f"by the stable {active_app.display_name} launcher."
        ),
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--skip-skill-sync",
        action="store_true",
        help="Publish desktop integration without refreshing existing managed skills.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    active_app = Application.active()
    arguments = parse_arguments(argv)
    pointer = arguments.installation_pointer
    if pointer is None:
        raw_pointer = os.environ.get(active_app.mcp_installation_pointer_variable())
        if raw_pointer is None:
            raise DesktopDeploymentError(
                f"{active_app.display_name} was not launched through a native "
                "installer-managed desktop integration."
            )
        pointer = Path(raw_pointer)
    report = refresh_installer_managed_desktop(
        pointer, refresh_skills=not arguments.skip_skill_sync
    )
    report.for_report_main()
    for result in report.skill_sync:
        result.for_result_main()
    if arguments.json:
        print(json.dumps(to_jsonable(report), sort_keys=True))
    else:
        print(
            f"Refreshed {active_app.display_name} desktop integration: "
            f"{report.launcher_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
