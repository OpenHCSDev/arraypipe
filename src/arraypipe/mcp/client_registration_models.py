"""Nominal models and registries for local MCP client registration."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import stat
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self, TextIO

from formbridge.runtime_platform import AgentRuntimePlatform
from python_introspect import to_jsonable

from arraypipe.agent.dto.common import SchemaVersionedOkResult
from arraypipe.application import Application
from arraypipe.registry import KeyedAutoRegistry, NominalTypeKeyedRegistry

import argparse
import hashlib
import json
import tempfile
from collections.abc import Iterator
from dataclasses import asdict
from uuid import uuid4
from arraypipe.application import FromActiveApplication


def path_is_redirected(path: Path) -> bool:
    """Reject links and Windows reparse points, including directory junctions."""
    if path.is_symlink():
        return True
    if sys.platform != "win32":
        return False
    try:
        attributes = path.lstat().st_file_attributes
    except FileNotFoundError:
        return False
    return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def unredirected_absolute_path(path: Path) -> Path:
    """Validate a mutation destination without following a redirected ancestor."""
    absolute = path.expanduser().absolute()
    if ".." in absolute.parts:
        raise ValueError("Destination must not contain parent traversal.")
    for current in (absolute, *absolute.parents):
        if path_is_redirected(current):
            raise ValueError(f"Refusing redirected destination: {current}")
    return absolute


@dataclass(frozen=True)
class AgentSkillBundle:
    """Skill resources discovered from their plugin manifest."""

    manifest_path: Path
    skills_root: Path

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> AgentSkillBundle:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        relative = manifest["skills"]
        if not isinstance(relative, str) or not relative.startswith("./"):
            raise ValueError("Plugin skills must be a ./-relative directory.")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Plugin skills must stay within the plugin.")
        plugin_root = manifest_path.parent.parent
        skills_root = plugin_root / path
        if path_is_redirected(skills_root) or not skills_root.is_dir():
            raise ValueError("Plugin skills directory is missing or redirected.")
        if not skills_root.resolve().is_relative_to(plugin_root.resolve()):
            raise ValueError("Plugin skills directory escapes its declaration owner.")
        return cls(manifest_path=manifest_path, skills_root=skills_root)

    def skill_roots(self) -> tuple[Path, ...]:
        roots = tuple(sorted(self.skills_root.iterdir()))
        if not roots:
            raise ValueError("Plugin declares no packaged skills.")
        for root in roots:
            if path_is_redirected(root) or not (root / "SKILL.md").is_file():
                raise ValueError(f"Invalid declared skill directory: {root}")
        return roots

    def source_paths(self) -> tuple[Path, ...]:
        sources = [self.manifest_path]
        for root in self.skill_roots():
            for path in sorted(root.rglob("*")):
                if path_is_redirected(path):
                    raise ValueError(f"Skill resources must not be symlinked: {path}")
                if path.is_file():
                    sources.append(path)
        return tuple(sources)


@dataclass(frozen=True)
class SkillSyncReceipt:
    """Ownership and previous bytes, not an independent skill catalogue."""

    schema: str
    package_version: str
    files: dict[str, str]

    filename = FromActiveApplication(lambda app: app.skill_receipt_filename())
    schema_version = FromActiveApplication(lambda app: app.skill_schema_version())

    @classmethod
    def for_source(cls, files: dict[str, str]) -> SkillSyncReceipt:
        return cls(cls.schema_version, Application.active().version, files)

    @classmethod
    def read(cls, root: Path) -> SkillSyncReceipt:
        receipt = cls(**json.loads((root / cls.filename).read_text(encoding="utf-8")))
        if receipt.schema != cls.schema_version or not isinstance(receipt.files, dict):
            raise ValueError(f"Unrecognised skill ownership receipt: {root}")
        return receipt

@dataclass(frozen=True)
class SkillSyncResult:
    path: str
    status: str
    backup_path: str | None = None

class SkillSyncPartialFailure(RuntimeError):
    """A later publication failed after these outcomes were already produced."""

    def __init__(self, results: tuple[SkillSyncResult, ...], error: Exception):
        super().__init__(str(error))
        self.results = results

def _fingerprint(root: Path) -> dict[str, str]:
    unredirected_absolute_path(root)
    receipt_filename = SkillSyncReceipt.filename
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path_is_redirected(path):
            raise ValueError(f"Refusing redirected skill resource: {path}")
        if (
            path.is_file()
            and path.relative_to(root).as_posix() != receipt_filename
        ):
            files[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return files

def _verify_directory_identity(path: Path, expected: os.stat_result) -> None:
    unredirected_absolute_path(path)
    actual = path.stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError(f"Directory changed during sync; refusing publication: {path}")

def installed_skill_bundle() -> AgentSkillBundle:
    """Resolve the skill declaration carried by the active application."""
    app = Application.active()
    return AgentSkillBundle.from_manifest(
        app.knowledge_layout.require_skill_repo_root(app.__name__)
        / app.require_agent_plugin_manifest_path()
    )

def sync_skills(
    skills_directory: Path,
    *,
    dry_run: bool = False,
    bundle: AgentSkillBundle | None = None,
    managed_only: bool = False,
) -> tuple[SkillSyncResult, ...]:
    """Install absent skills or update unchanged managed copies; retain backups."""
    owner = bundle or installed_skill_bundle()
    owner.source_paths()
    destination = unredirected_absolute_path(skills_directory)
    roots = owner.skill_roots()
    receipt_filename = SkillSyncReceipt.filename
    planned: list[tuple[Path, Path, SkillSyncReceipt, SkillSyncReceipt | None]] = []
    for source in roots:
        target = destination / source.name
        if managed_only and not (target / receipt_filename).is_file():
            continue
        unredirected_absolute_path(target)
        if source.resolve().is_relative_to(
            target.resolve()
        ) or target.resolve().is_relative_to(source.resolve()):
            raise ValueError("Skill destination must not overlap its source.")
        desired = SkillSyncReceipt.for_source(_fingerprint(source))
        previous = None
        if target.exists():
            try:
                previous = SkillSyncReceipt.read(target)
            except (OSError, ValueError, TypeError) as exc:
                raise ValueError(f"Unmanaged skill left unchanged: {target}") from exc
            if _fingerprint(target) != previous.files:
                raise ValueError(f"Locally modified skill left unchanged: {target}")
        planned.append((source, target, desired, previous))

    results: list[SkillSyncResult] = []
    try:
        results.extend(_sync_planned_skills(destination, planned, dry_run=dry_run))
    except Exception as exc:
        if results:
            raise SkillSyncPartialFailure(tuple(results), exc) from exc
        raise
    return tuple(results)

def _sync_planned_skills(
    destination: Path,
    planned: list[tuple[Path, Path, SkillSyncReceipt, SkillSyncReceipt | None]],
    *,
    dry_run: bool,
) -> Iterator[SkillSyncResult]:
    """Yield each completed outcome before attempting the next publication."""
    app_name = Application.active().name
    receipt_filename = SkillSyncReceipt.filename
    for source, target, desired, previous in planned:
        if previous == desired:
            yield SkillSyncResult(str(target), "unchanged")
            continue
        status = "installed" if previous is None else "updated"
        if dry_run:
            planned_status = "would_install" if previous is None else "would_update"
            yield SkillSyncResult(str(target), planned_status)
            continue
        destination.mkdir(parents=True, exist_ok=True)
        unredirected_absolute_path(target)
        destination_identity = destination.stat()
        stage = Path(tempfile.mkdtemp(prefix=f".{source.name}-", dir=destination))
        stage_identity = stage.stat()
        backup = None
        try:
            shutil.copytree(source, stage, dirs_exist_ok=True)
            unredirected_absolute_path(target)
            _verify_directory_identity(destination, destination_identity)
            _verify_directory_identity(stage, stage_identity)
            if _fingerprint(stage) != desired.files:
                raise ValueError(
                    "Skill source changed during staging; refusing publication."
                )
            _verify_directory_identity(stage, stage_identity)
            (stage / receipt_filename).write_text(
                json.dumps(asdict(desired), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if previous is not None:
                if (
                    SkillSyncReceipt.read(target) != previous
                    or _fingerprint(target) != previous.files
                ):
                    raise ValueError(
                        f"Skill changed during sync; left unchanged: {target}"
                    )
                backup = destination / f".{source.name}.{app_name}-backup-{uuid4().hex}"
                _verify_directory_identity(destination, destination_identity)
                unredirected_absolute_path(target)
                os.replace(target, backup)
            elif os.path.lexists(target):
                raise ValueError(
                    f"Skill appeared during sync; left unchanged: {target}"
                )
            try:
                _verify_directory_identity(destination, destination_identity)
                _verify_directory_identity(stage, stage_identity)
                os.replace(stage, target)
            except (OSError, ValueError):
                if backup is not None:
                    _verify_directory_identity(destination, destination_identity)
                    unredirected_absolute_path(target)
                    os.replace(backup, target)
                raise
            yield SkillSyncResult(str(target), status, str(backup) if backup else None)
        finally:
            try:
                unredirected_absolute_path(stage)
                if stage.exists() and (stage.stat().st_dev, stage.stat().st_ino) == (
                    stage_identity.st_dev,
                    stage_identity.st_ino,
                ):
                    shutil.rmtree(stage)
            except ValueError:
                pass

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("sync",))
    parser.add_argument("--skills-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        results = sync_skills(arguments.skills_dir, dry_run=arguments.dry_run)
    except SkillSyncPartialFailure as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "results": [asdict(result) for result in exc.results],
                }
            )
        )
        return 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "package_version": Application.active().version,
                "results": [asdict(result) for result in results],
            }
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())



class ClientRegistrationStatus(KeyedAutoRegistry, registry_key="name"):
    """Installer-facing outcome of registering one client.

    Each outcome is a subclass; ``name`` is its spelling in the installer
    report.
    """

    @classmethod
    def failure_results(
        cls, result: ClientRegistrationResult
    ) -> tuple[ClientRegistrationResult, ...]:
        del result
        return ()

    @classmethod
    def synchronize_skills_for(
        cls,
        result: ClientRegistrationResult,
        host: ClientRegistrationEnvironment,
    ) -> ClientSkillSyncResult | None:
        target_cls = McpClientRegistrationTarget.target_for_id(result.target_id)
        assert target_cls is not None  # Successful results came from registered owners.
        return target_cls(host).synchronise_skills(required=result.required)

    @classmethod
    def report_stream(cls) -> TextIO:
        return sys.stdout


class ClientRegistered(ClientRegistrationStatus):
    name = "registered"


class ClientUpdated(ClientRegistrationStatus):
    name = "updated"


class ClientUnchanged(ClientRegistrationStatus):
    name = "unchanged"


class ClientRegistrationFailed(ClientRegistrationStatus):
    name = "failed"

    @classmethod
    def failure_results(
        cls, result: ClientRegistrationResult
    ) -> tuple[ClientRegistrationResult, ...]:
        return (result,)

    @classmethod
    def synchronize_skills_for(
        cls,
        result: ClientRegistrationResult,
        host: ClientRegistrationEnvironment,
    ) -> ClientSkillSyncResult | None:
        del result, host
        return None

    @classmethod
    def report_stream(cls) -> TextIO:
        return sys.stderr


@dataclass(frozen=True, slots=True)
class McpLauncherSpec:
    """Stable stdio launcher supplied by a native installer."""

    command: str
    arguments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        command_path = Path(self.command).expanduser()
        if not command_path.is_absolute():
            raise ValueError("MCP launcher command must be an absolute path.")
        if not all(isinstance(argument, str) for argument in self.arguments):
            raise TypeError("MCP launcher arguments must all be strings.")
        object.__setattr__(self, "command", os.fspath(command_path))

    def stdio_server_entry(self) -> dict[str, object]:
        """Return the shared strict JSON representation for stdio clients."""
        return {
            "command": self.command,
            "args": list(self.arguments),
        }


ProcessRunner = Callable[..., subprocess.CompletedProcess[str]]
ExecutableResolver = Callable[[str], str | None]


@dataclass(frozen=True, slots=True)
class ClientRegistrationEnvironment:
    """Injectable host boundary used by registered client targets."""

    home: Path
    environ: Mapping[str, str]
    platform: type[AgentRuntimePlatform]
    executable_resolver: ExecutableResolver
    process_runner: ProcessRunner

    @classmethod
    def current(cls) -> ClientRegistrationEnvironment:
        """Capture the current user's client-registration environment."""
        return cls(
            home=Path.home(),
            environ=dict(os.environ),
            platform=AgentRuntimePlatform.current_type(),
            executable_resolver=shutil.which,
            process_runner=subprocess.run,
        )

    def executable(self, candidates: Sequence[str]) -> str | None:
        """Resolve the first usable executable from a client's candidates."""
        for candidate in candidates:
            resolved = self.executable_resolver(candidate)
            if resolved:
                return resolved
        return None


@dataclass(frozen=True)
class ClaudeDesktopPlatformSemanticsABC(
    NominalTypeKeyedRegistry,
    registry_family=True,
):
    """Registered owner of Claude Desktop paths for one supported platform."""

    environment: ClientRegistrationEnvironment

    @abstractmethod
    def config_path(self) -> Path:
        """Return the documented per-user Claude Desktop configuration path."""
        raise NotImplementedError

    @abstractmethod
    def installation_paths(self) -> tuple[Path, ...]:
        """Return stable desktop-app paths, excluding Claude Code CLI paths."""
        raise NotImplementedError

    def desktop_app_installed(self) -> bool:
        """Return whether a declared desktop application path exists."""
        return any(path.exists() for path in self.installation_paths())


@dataclass(frozen=True, kw_only=True)
class StatusConfigPathMixin:
    """Shared status, config_path, backup_path declarations."""

    __slots__ = ()

    status: type[ClientRegistrationStatus]
    config_path: str | None
    backup_path: str | None
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ClientConfigMutation(StatusConfigPathMixin):
    """Leaf-owned configuration mutation without duplicated client identity."""

    @classmethod
    def unchanged(cls, path: Path, message: str) -> Self:
        return cls(
            status=ClientUnchanged,
            config_path=os.fspath(path),
            backup_path=None,
            message=message,
        )

    @classmethod
    def recorded(
        cls,
        *,
        status: type[ClientRegistrationStatus],
        path: Path,
        backup_path: str | None,
        message: str,
    ) -> Self:
        return cls(
            status=status,
            config_path=os.fspath(path),
            backup_path=backup_path,
            message=message,
        )


@dataclass(frozen=True, kw_only=True)
class ClientTargetRegistrationFields:
    """Shared target identifier and required flag for MCP client registration outcomes."""

    __slots__ = ()

    target_id: str
    required: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ClientRegistrationResult(ClientTargetRegistrationFields, StatusConfigPathMixin):
    """Structured result for one explicitly requested or detected target."""

    display_name: str
    detected: bool

    @classmethod
    def from_mutation(
        cls,
        target: type[McpClientRegistrationTarget],
        mutation: ClientConfigMutation,
        *,
        required: bool,
        detected: bool,
    ) -> ClientRegistrationResult:
        """Attach the owning target identity to a leaf mutation."""
        return cls(
            target_id=target.require_target_id(),
            display_name=target.display_name,
            status=mutation.status,
            required=required,
            detected=detected,
            config_path=mutation.config_path,
            backup_path=mutation.backup_path,
            message=mutation.message,
        )

    @classmethod
    def failure(
        cls,
        *,
        target_id: str,
        display_name: str,
        required: bool,
        detected: bool,
        message: str,
        config_path: Path | None = None,
    ) -> ClientRegistrationResult:
        """Construct a failure result at an orchestration boundary."""
        return cls(
            target_id=target_id,
            display_name=display_name,
            status=ClientRegistrationFailed,
            required=required,
            detected=detected,
            config_path=os.fspath(config_path) if config_path is not None else None,
            backup_path=None,
            message=message,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ClientSkillSyncResult(ClientTargetRegistrationFields):
    """Skill outcome independent of the client's MCP connection outcome."""

    results: tuple[SkillSyncResult, ...] = ()
    error: str | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None

    @classmethod
    def for_target(
        cls,
        target: type[McpClientRegistrationTarget],
        *,
        required: bool,
        results: tuple[SkillSyncResult, ...] = (),
        error: str | None = None,
    ) -> Self:
        return cls(
            target_id=target.require_target_id(),
            required=required,
            results=results,
            error=error,
        )

    def for_result_main(self) -> None:
        """Report skill sync warning without failing desktop deployment."""
        if self.error is not None:
            print(
                f"WARNING: {self.target_id} analysis skills were not refreshed: "
                f"{self.error} Desktop integration remains published.",
                file=sys.stderr,
            )

    def print_cli_summary(self) -> None:
        """Print concise CLI summary for this target's skill sync."""
        if self.error is not None:
            print(f"{self.target_id} skills: {self.error}", file=sys.stderr)
        else:
            for skill in self.results:
                print(f"{self.target_id} skill: {skill.status} - {skill.path}")


@dataclass(frozen=True, slots=True)
class ClientRegistrationReport(SchemaVersionedOkResult):
    """Installer-facing aggregate with explicit partial-success semantics."""

    required_ok: bool
    results: tuple[ClientRegistrationResult, ...]
    skill_sync: tuple[ClientSkillSyncResult, ...] = ()

    @classmethod
    def from_results(
        cls,
        results: Sequence[ClientRegistrationResult],
        skill_sync: Sequence[ClientSkillSyncResult] = (),
    ) -> ClientRegistrationReport:
        """Summarize all attempted registrations without erasing successes."""
        frozen_results = tuple(results)
        frozen_skill_sync = tuple(skill_sync)
        failed = tuple(
            item
            for result in frozen_results
            for item in result.status.failure_results(result)
        )
        return cls(
            schema_version=Application.active().mcp_client_registration_schema_version(),
            ok=not failed
            and not any(result.failed for result in frozen_skill_sync),
            required_ok=(
                not any(result.required for result in failed)
                and not any(
                    result.required and result.failed
                    for result in frozen_skill_sync
                )
            ),
            results=frozen_results,
            skill_sync=frozen_skill_sync,
        )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-native installer payload."""
        return dict(to_jsonable(self))


@dataclass(frozen=True)
class McpClientRegistrationTarget(
    KeyedAutoRegistry,
    registry_key="target_id",
):
    """True owner for local MCP client detection and configuration."""

    __registry_name__ = "MCP client registration target"

    environment: ClientRegistrationEnvironment

    target_id: ClassVar[str | None] = None
    display_name: ClassVar[str] = ""

    def skill_directory(self) -> Path | None:
        """Return a documented discovery directory, or no skill capability."""
        return None

    def alternate_skill_directories(self) -> tuple[Path, ...]:
        """Return other known discovery paths that must not contain duplicates."""
        return ()

    def synchronise_skills(
        self,
        *,
        required: bool = False,
        managed_only: bool = False,
    ) -> ClientSkillSyncResult | None:
        """Sync the packaged bundle through this client's declared capability."""
        try:
            directory = self.skill_directory()
            if directory is None:
                return None
            bundle = installed_skill_bundle()
            roots = bundle.skill_roots()
            receipt_filename = SkillSyncReceipt.filename
            if managed_only:
                roots = tuple(
                    root
                    for root in roots
                    if (directory / root.name / receipt_filename).is_file()
                )
            if not roots:
                return None
            for alternate in self.alternate_skill_directories():
                if alternate == directory:
                    continue
                for root in roots:
                    existing = alternate / root.name
                    if existing.exists() or path_is_redirected(existing):
                        raise ValueError(
                            f"Existing skill left unchanged: {existing}. "
                            "Resolve duplicate discovery before enabling managed sync."
                        )
            return ClientSkillSyncResult.for_target(
                type(self),
                required=required,
                results=sync_skills(
                    directory, bundle=bundle, managed_only=managed_only
                ),
            )
        except SkillSyncPartialFailure as exc:
            return ClientSkillSyncResult.for_target(
                type(self),
                required=required,
                results=exc.results,
                error=str(exc),
            )
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, LookupError) as exc:
            return ClientSkillSyncResult.for_target(
                type(self),
                required=required,
                error=str(exc),
            )

    @classmethod
    def require_target_id(cls) -> str:
        """Return the declared stable target identity."""
        if cls.target_id is None:
            raise ValueError(f"{cls.__name__} must declare target_id.")
        return cls.target_id

    @classmethod
    def registered_targets(
        cls,
    ) -> tuple[type[McpClientRegistrationTarget], ...]:
        """Return all concrete client targets in declaration order."""
        return tuple(cls.__registry__.values())

    @classmethod
    def target_for_id(
        cls,
        target_id: str,
    ) -> type[McpClientRegistrationTarget] | None:
        """Resolve a target through the root registry."""
        return cls.__registry__.get(target_id)

    @abstractmethod
    def detected(self) -> bool:
        """Return whether this local client is installed or configured."""

    @abstractmethod
    def register(
        self,
        launcher: McpLauncherSpec,
    ) -> ClientConfigMutation:
        """Project the stable launcher into this client's owned surface."""

    def diagnostic_config_path(self) -> Path | None:
        """Return a useful path for failure diagnostics when one exists."""
        return None


class ConfigPathDiagnosticMixin(McpClientRegistrationTarget):
    """Registration target whose diagnostic path is its own config path."""

    executable_candidates: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def config_path(self) -> Path | None:
        """Return the client's per-user configuration path."""

    def diagnostic_config_path(self) -> Path | None:
        return self.config_path()

    def detected(self) -> bool:
        config_path = self.config_path()
        return (
            config_path is not None
            and (config_path.exists() or config_path.parent.exists())
        ) or self.environment.executable(self.executable_candidates) is not None
