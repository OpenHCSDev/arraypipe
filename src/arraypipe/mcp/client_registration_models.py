"""Nominal models and registries for local MCP client registration."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self, TextIO

from formbridge.runtime_platform import AgentRuntimePlatform
from python_introspect import to_jsonable

from arraypipe.agent.dto.common import SchemaVersionedOkResult
from arraypipe.agent.skill_bundle import path_is_redirected
from arraypipe.agent.skill_sync import (
    SkillSyncPartialFailure,
    SkillSyncReceipt,
    SkillSyncResult,
    installed_skill_bundle,
    sync_skills,
)
from arraypipe.application import Application
from arraypipe.registry import KeyedAutoRegistry, NominalTypeKeyedRegistry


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
        target = McpClientRegistrationTarget.target_for_id(result.target_id)
        assert target is not None  # Successful results came from registered owners.
        return target.synchronise_skills(host, required=result.required)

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


class ClaudeDesktopPlatformSemanticsABC(
    NominalTypeKeyedRegistry, registry_family=True
):
    """Registered owner of Claude Desktop paths for one supported platform."""

    @abstractmethod
    def config_path(self, environment: ClientRegistrationEnvironment) -> Path:
        """Return the documented per-user Claude Desktop configuration path."""
        raise NotImplementedError

    @abstractmethod
    def installation_paths(
        self,
        environment: ClientRegistrationEnvironment,
    ) -> tuple[Path, ...]:
        """Return stable desktop-app paths, excluding Claude Code CLI paths."""
        raise NotImplementedError

    def desktop_app_installed(
        self,
        environment: ClientRegistrationEnvironment,
    ) -> bool:
        """Return whether a declared desktop application path exists."""
        return any(path.exists() for path in self.installation_paths(environment))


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


class McpClientRegistrationTarget(KeyedAutoRegistry, registry_key="target_id"):
    """True owner for local MCP client detection and configuration."""

    __registry_name__ = "MCP client registration target"

    target_id: ClassVar[str | None] = None
    display_name: ClassVar[str] = ""

    @classmethod
    def skill_directory(cls, environment: ClientRegistrationEnvironment) -> Path | None:
        """Return a documented discovery directory, or no skill capability."""
        del environment
        return None

    @classmethod
    def alternate_skill_directories(
        cls, environment: ClientRegistrationEnvironment
    ) -> tuple[Path, ...]:
        """Return other known discovery paths that must not contain duplicates."""
        del environment
        return ()

    @classmethod
    def synchronise_skills(
        cls,
        environment: ClientRegistrationEnvironment,
        *,
        required: bool = False,
        managed_only: bool = False,
    ) -> ClientSkillSyncResult | None:
        """Sync the packaged bundle through this client's declared capability."""
        try:
            directory = cls.skill_directory(environment)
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
            for alternate in cls.alternate_skill_directories(environment):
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
                cls,
                required=required,
                results=sync_skills(
                    directory, bundle=bundle, managed_only=managed_only
                ),
            )
        except SkillSyncPartialFailure as exc:
            return ClientSkillSyncResult.for_target(
                cls,
                required=required,
                results=exc.results,
                error=str(exc),
            )
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, LookupError) as exc:
            return ClientSkillSyncResult.for_target(
                cls,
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

    @classmethod
    @abstractmethod
    def detected(cls, environment: ClientRegistrationEnvironment) -> bool:
        """Return whether this local client is installed or configured."""

    @classmethod
    @abstractmethod
    def register(
        cls,
        launcher: McpLauncherSpec,
        environment: ClientRegistrationEnvironment,
    ) -> ClientConfigMutation:
        """Project the stable launcher into this client's owned surface."""

    @classmethod
    def diagnostic_config_path(
        cls,
        environment: ClientRegistrationEnvironment,
    ) -> Path | None:
        """Return a useful path for failure diagnostics when one exists."""
        del environment
        return None


class ConfigPathDiagnosticMixin(McpClientRegistrationTarget):
    """Registration target whose diagnostic path is its own config path."""

    executable_candidates: ClassVar[tuple[str, ...]] = ()

    @classmethod
    @abstractmethod
    def config_path(cls, environment: ClientRegistrationEnvironment) -> Path | None:
        """Return the client's per-user configuration path."""

    @classmethod
    def diagnostic_config_path(
        cls,
        environment: ClientRegistrationEnvironment,
    ) -> Path | None:
        return cls.config_path(environment)

    @classmethod
    def detected(cls, environment: ClientRegistrationEnvironment) -> bool:
        config_path = cls.config_path(environment)
        return (
            config_path is not None
            and (config_path.exists() or config_path.parent.exists())
        ) or environment.executable(cls.executable_candidates) is not None
