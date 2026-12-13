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
