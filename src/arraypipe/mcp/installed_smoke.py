"""Wheel-origin headless MCP protocol, capability-surface, and knowledge smoke verifier."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import distribution
from pathlib import Path
from typing import TypeVar

from python_introspect import JsonValue

from arraypipe.agent.capabilities import DesktopLocalCapabilitySurfaceProfile
from arraypipe.agent.capability_declarations import (
    AgentCapabilitySearchRequest,
    AgentCapabilitySearchResult,
    FullLocalCapabilitySurfaceProfile,
    LocalCapabilitySurfaceProfile,
)
from arraypipe.agent.capability_exposition import AgentCapabilitySummary
from arraypipe.agent.dto.knowledge import KnowledgeBaseCatalog, KnowledgeBaseDocument
from arraypipe.agent.dto.mcp import McpServerHealthResult
from arraypipe.agent.path_policy import AgentPathPolicy, agent_temporary_root
from arraypipe.application import Application
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.mcp.dev_client_models import (
    McpDevToolResult,
    require_mcp_server_import_authority,
)
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.kernel_smoke_app import activate_default_kernel_smoke
from arraypipe.mcp.dev_client_wire_models import (
    McpDevServerSpec,
    mcp_tool_metadata_from_wire,
)
from arraypipe.model_training.run_directory import ModelTraining

PayloadT = TypeVar("PayloadT")
_PROTOCOL_CALL_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True, slots=True)
class InstalledSmokePackageIdentity:
    """Shared installed-distribution identity reported by MCP and Qt smoke probes."""

    application_name: str
    application_version: str
    package_path: str


@dataclass(frozen=True, slots=True)
class InstalledMcpSmokeResult(InstalledSmokePackageIdentity):
    """Structured acceptance evidence from headless stdio MCP verification."""

    console_scripts: tuple[str, ...]
    full_surface_tool_count: int
    headless_execution_tools: tuple[str, ...]
    health_status: str
    knowledge_document_count: int
    knowledge_root: str
    mcp_surface_profile: str
    mcp_tool_count: int
    native_example_source_count: int
    packaged_resource_count: int
    working_directory: str

    def to_payload(self) -> dict[str, object]:
        return dict(asdict(self))


def installed_interpreter_roots() -> tuple[Path, ...]:
    """Return active and base interpreter roots so in-tree wheel venvs stay valid."""
    return tuple(
        dict.fromkeys((Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()))
    )


def assert_not_source_checkout_import(
    *,
    package_path: Path,
    forbidden_root: Path,
) -> None:
    """Reject a source-checkout import while permitting an in-tree virtual environment."""
    resolved_pkg = package_path.resolve()
    resolved_forbidden = forbidden_root.resolve()
    for interp_root in installed_interpreter_roots():
        if resolved_pkg.is_relative_to(interp_root):
            return
    if resolved_pkg.is_relative_to(resolved_forbidden):
        raise AssertionError(
            "Smoke test imported the source checkout instead of the installed wheel: "
            f"{resolved_pkg}"
        )


def activate_smoke_application(app_spec: str) -> type[Application]:
    """Activate ``app_spec`` (``module`` or ``module:Class``) or the kernel default."""
    cleaned = app_spec.strip()
    if cleaned:
        if ":" in cleaned:
            Application.from_declaration_name(cleaned).activate()
        else:
            importlib.import_module(cleaned)
        active = Application.active()
        if not AxisFamily.active_or_none():
            ModelTraining.activate()
        return active
    if existing := Application.active_or_none():
        if not AxisFamily.active_or_none():
            ModelTraining.activate()
        return existing
    return activate_default_kernel_smoke()


def verify_installed_console_scripts(
    distribution_name: str,
    *,
    require_any: bool = False,
) -> tuple[str, ...]:
    """Verify every console_scripts entry point declared by ``distribution_name``."""
    entry_points = tuple(
        ep
        for ep in distribution(distribution_name).entry_points
        if ep.group == "console_scripts"
    )
    if require_any and not entry_points:
        raise AssertionError(
            f"Installed distribution {distribution_name!r} declares no console scripts."
        )
    search_path = os.pathsep.join(
        (str(Path(sys.executable).parent), os.environ.get("PATH", ""))
    )
    for ep in entry_points:
        if not shutil.which(ep.name, path=search_path):
            raise AssertionError(f"Installed console script is missing from PATH: {ep.name}")
        loaded = ep.load()
        if not callable(loaded):
            raise AssertionError(
                f"Installed console script does not resolve to a callable: {ep.name}={ep.value}"
            )
    return tuple(sorted(ep.name for ep in entry_points))


async def _call_typed_tool(
    session: McpDevStdioSession,
    tool_name: str,
    arguments: Mapping[str, JsonValue],
    contract: type[PayloadT],
) -> PayloadT:
    raw = await session.call_tool(
        tool_name,
        arguments,
        timeout_seconds=_PROTOCOL_CALL_TIMEOUT_SECONDS,
    )
    return McpDevToolResult.from_payload(tool_name, raw).require_decoded_payload(contract)


async def _search_all_declared_tools(
    session: McpDevStdioSession,
    active_app: type[Application],
) -> tuple[str, tuple[AgentCapabilitySummary, ...]]:
    tool_name = active_app.qualified_name("search_capabilities")
    collected: list[AgentCapabilitySummary] = []
    offset = 0
    surface_profile = ""
    while True:
        page = await _call_typed_tool(
            session,
            tool_name,
            {
                "kind": "tool",
                "limit": AgentCapabilitySearchRequest.MAXIMUM_LIMIT,
                "offset": offset,
            },
            AgentCapabilitySearchResult,
        )
        surface_profile = page.surface_profile
        collected.extend(page.capabilities)
        if not page.next_offset or len(collected) >= page.matched_count:
            break
        offset = page.next_offset
    return surface_profile, tuple(collected)


def _verify_health_contract(
    health: McpServerHealthResult,
    *,
    active_app: type[Application],
    installed_version: str,
    forbidden_root: Path,
) -> None:
    require_mcp_server_import_authority(health, active_app.import_authority().current())
    assert_not_source_checkout_import(
        package_path=Path(health.server_source_path),
        forbidden_root=forbidden_root,
    )
    assert_not_source_checkout_import(
        package_path=Path(health.application_import_root),
        forbidden_root=forbidden_root,
    )
    if health.status != "ok":
        raise AssertionError(f"Installed MCP health check failed: {health}")
    if health.application_version != installed_version:
        raise AssertionError(
            "Installed MCP health version diverged from wheel metadata: "
            f"health={health.application_version} wheel={installed_version}"
        )
    if not health.packaged_resources_ready or health.missing_packaged_resource_paths:
        raise AssertionError(f"Installed MCP packaged resources are incomplete: {health}")


async def _verify_surface_tools_and_health(
    session: McpDevStdioSession,
    *,
    active_app: type[Application],
    expected_profile: LocalCapabilitySurfaceProfile,
    installed_version: str,
    forbidden_root: Path,
) -> tuple[McpServerHealthResult, set[str]]:
    await session.initialize(timeout_seconds=_PROTOCOL_CALL_TIMEOUT_SECONDS)
    tools = tuple(
        mcp_tool_metadata_from_wire(item)
        for item in await session.list_tools(timeout_seconds=_PROTOCOL_CALL_TIMEOUT_SECONDS)
    )
    health = await _call_typed_tool(
        session,
        active_app.qualified_name("health_check"),
        {},
        McpServerHealthResult,
    )
    _verify_health_contract(
        health,
        active_app=active_app,
        installed_version=installed_version,
        forbidden_root=forbidden_root,
    )
    surface_name, summaries = await _search_all_declared_tools(session, active_app)
    if surface_name != expected_profile.name:
        raise AssertionError(
            f"MCP surface reported {surface_name!r}, expected {expected_profile.name!r}."
        )
    declared_tools = {cap.name for cap in summaries}
    listed_tools = {tool.name for tool in tools}
    if listed_tools != declared_tools:
        raise AssertionError(
            f"MCP listed tools diverged from capability registry ({expected_profile.name}): "
            f"listed={sorted(listed_tools)} declared={sorted(declared_tools)}"
        )
    if not all(tool.output_schema for tool in tools):
        raise AssertionError(
            f"One or more {expected_profile.name} MCP tools omitted outputSchema."
        )
    return health, listed_tools


async def _exercise_desktop_and_full_mcp_surfaces(
    *,
    active_app: type[Application],
    installed_version: str,
    forbidden_root: Path,
    working_directory: Path,
    require_knowledge: bool,
) -> tuple[McpServerHealthResult, int, int, int, int, tuple[str, ...]]:
    desktop_profile = DesktopLocalCapabilitySurfaceProfile()
    desktop_spec = McpDevServerSpec(sys.executable, surface_profile=desktop_profile)
    native_example_count = 0

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as desktop_err:
        async with McpDevStdioSession(desktop_spec, desktop_err) as session:
            health, listed_tools = await _verify_surface_tools_and_health(
                session,
                active_app=active_app,
                expected_profile=desktop_profile,
                installed_version=installed_version,
                forbidden_root=forbidden_root,
            )
            catalog = await _call_typed_tool(
                session,
                active_app.qualified_name("list_knowledge_documents"),
                {},
                KnowledgeBaseCatalog,
            )
            doc_ids = tuple(sorted(doc.document_id for doc in catalog.documents))
            if require_knowledge and not doc_ids:
                raise AssertionError("Installed knowledge catalog is unexpectedly empty.")
            get_doc_tool = active_app.qualified_name("get_knowledge_document")
            for doc_id in doc_ids:
                doc_payload = await _call_typed_tool(
                    session,
                    get_doc_tool,
                    {"document_id": doc_id, "max_chars": 1_000},
                    KnowledgeBaseDocument,
                )
                if doc_payload.errors or not doc_payload.content:
                    raise AssertionError(
                        f"Installed knowledge document {doc_id!r} is unreadable: {doc_payload}"
                    )
                if doc_id == f"{active_app.name}_example_corpus_map":
                    py_sections = tuple(
                        sec for sec in doc_payload.sections if sec.title.endswith(".py")
                    )
                    if not py_sections:
                        raise AssertionError(
                            f"{doc_id!r} exposed no native Python example sections."
                        )
                    native_example_count = len(py_sections)
                    for sec in py_sections:
                        sec_doc = await _call_typed_tool(
                            session,
                            get_doc_tool,
                            {
                                "document_id": doc_id,
                                "section_id": sec.section_id,
                                "max_chars": 50_000,
                            },
                            KnowledgeBaseDocument,
                        )
                        if sec_doc.errors or ".. code-block:: python" not in sec_doc.content:
                            raise AssertionError(
                                f"Native example section {sec.section_id!r} is unreadable: {sec_doc}"
                            )

    readable_key = AgentPathPolicy.readable_roots_environment_key()
    writable_key = AgentPathPolicy.writable_roots_environment_key()
    previous_readable = os.environ.get(readable_key, "")
    previous_writable = os.environ.get(writable_key, "")
    os.environ[readable_key] = str(working_directory)
    os.environ[writable_key] = str(working_directory)
    try:
        full_profile = FullLocalCapabilitySurfaceProfile()
        full_spec = McpDevServerSpec(sys.executable, surface_profile=full_profile)
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as full_err:
            async with McpDevStdioSession(full_spec, full_err) as full_session:
                _full_health, full_tool_names = await _verify_surface_tools_and_health(
                    full_session,
                    active_app=active_app,
                    expected_profile=full_profile,
                    installed_version=installed_version,
                    forbidden_root=forbidden_root,
                )
                exec_search = await _call_typed_tool(
                    full_session,
                    active_app.qualified_name("search_capabilities"),
                    {
                        "workflow_group": "headless_execution",
                        "limit": AgentCapabilitySearchRequest.MAXIMUM_LIMIT,
                    },
                    AgentCapabilitySearchResult,
                )
                expected_controls = {
                    active_app.qualified_name(op_name)
                    for op_name in (
                        "add_datasets",
                        "set_dataset_pipeline",
                        "initialize_datasets",
                        "compile_datasets",
                        "run_datasets",
                        "stop_execution",
                        "session_datasets",
                        "session_events",
                    )
                }
                found_controls = {item.name for item in exec_search.capabilities}
                if not expected_controls <= found_controls:
                    raise AssertionError(
                        "Headless execution controls missing from search_capabilities: "
                        f"missing={sorted(expected_controls - found_controls)}"
                    )
    finally:
        if previous_readable:
            os.environ[readable_key] = previous_readable
        else:
            os.environ.pop(readable_key, None)
        if previous_writable:
            os.environ[writable_key] = previous_writable
        else:
            os.environ.pop(writable_key, None)

    return (
        health,
        len(listed_tools),
        len(full_tool_names),
        len(doc_ids),
        native_example_count,
        tuple(sorted(expected_controls)),
    )


def run_installed_mcp_smoke(
    *,
    forbidden_root: Path,
    app_spec: str = "",
    evidence_directory: Path | None = None,
    require_console_scripts: bool = False,
) -> InstalledMcpSmokeResult:
    """Verify wheel-origin MCP server health, capabilities, and knowledge over stdio."""
    resolved_forbidden = forbidden_root.resolve()
    active_app = activate_smoke_application(app_spec)
    os.environ.update({active_app.environment_variable("CPU_ONLY"): "true"})

    authority = active_app.import_authority().current()
    pkg_mod = importlib.import_module(authority.package_name)
    pkg_file = pkg_mod.__file__ or ""
    if not pkg_file:
        raise AssertionError(f"Package {authority.package_name!r} has no __file__.")
    package_path = Path(pkg_file).resolve()
    assert_not_source_checkout_import(
        package_path=package_path,
        forbidden_root=resolved_forbidden,
    )

    dist_name = active_app.distribution.distribution_name()
    installed_version = distribution(dist_name).version
    console_scripts = verify_installed_console_scripts(
        dist_name,
        require_any=require_console_scripts,
    )

    require_knowledge, knowledge_root = (
        active_app.knowledge_layout.verify_installed_smoke_layout(
            package_path=package_path,
            forbidden_root=resolved_forbidden,
        )
    )

    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(
        prefix=f"{active_app.name}-installed-mcp-",
        dir=agent_temporary_root(),
    ) as tmp_dir:
        work_dir = Path(tmp_dir).resolve()
        os.chdir(work_dir)
        try:
            (
                health,
                desktop_count,
                full_count,
                doc_count,
                example_count,
                exec_controls,
            ) = asyncio.run(
                _exercise_desktop_and_full_mcp_surfaces(
                    active_app=active_app,
                    installed_version=installed_version,
                    forbidden_root=resolved_forbidden,
                    working_directory=work_dir,
                    require_knowledge=require_knowledge,
                )
            )
        finally:
            os.chdir(original_cwd)

    result = InstalledMcpSmokeResult(
        application_name=active_app.name,
        application_version=installed_version,
        package_path=str(package_path),
        console_scripts=console_scripts,
        full_surface_tool_count=full_count,
        headless_execution_tools=exec_controls,
        health_status=health.status,
        knowledge_document_count=doc_count,
        knowledge_root=str(knowledge_root),
        mcp_surface_profile="desktop",
        mcp_tool_count=desktop_count,
        native_example_source_count=example_count,
        packaged_resource_count=health.packaged_resource_count,
        working_directory=str(work_dir),
    )
    if evidence_directory:
        resolved_evidence = evidence_directory.resolve()
        resolved_evidence.mkdir(parents=True, exist_ok=True)
        (resolved_evidence / "mcp-smoke.json").write_text(
            json.dumps(result.to_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forbid-import-root",
        type=Path,
        required=True,
        help="Source checkout root that must not own the imported package.",
    )
    parser.add_argument(
        "--evidence-directory",
        type=Path,
        default=None,
        help="Optional directory receiving mcp-smoke.json acceptance evidence.",
    )
    parser.add_argument(
        "--app",
        default="",
        help="Application module or module:Class declaration (defaults to ArrayPipe kernel smoke app).",
    )
    parser.add_argument(
        "--require-console-scripts",
        action="store_true",
        help="Require at least one console_scripts entry point on the distribution.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_installed_mcp_smoke(
        forbidden_root=args.forbid_import_root,
        app_spec=args.app,
        evidence_directory=args.evidence_directory,
        require_console_scripts=args.require_console_scripts,
    )
    print(json.dumps(result.to_payload(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
