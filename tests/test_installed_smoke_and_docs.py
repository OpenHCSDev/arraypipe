"""End-to-end tests for hoisted MCP/Qt smoke verifiers and Sphinx config extension."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import arraypipe.mcp.installed_smoke as mcp_smoke_mod
import arraypipe.mcp.kernel_smoke_app as kernel_smoke_mod
import arraypipe.qt.installed_smoke as qt_smoke_mod
from arraypipe.agent.services.knowledge_document_projection import (
    expand_config_reference_directives,
)
from arraypipe.application import Application, InstalledDistribution
from arraypipe.array_callable.application_function_registry import ApplicationFunctionRegistry
from arraypipe.mcp.installed_smoke import (
    assert_not_source_checkout_import,
    run_installed_mcp_smoke,
)
from arraypipe.mcp.kernel_smoke_app import activate_default_kernel_smoke
from arraypipe.qt.installed_smoke import (
    INSTALLED_GUI_SMOKE_TIMING,
    resolve_qt_app_class,
)


def test_installed_mcp_smoke_verifies_desktop_and_full_surfaces(tmp_path: Path) -> None:
    forbidden_checkout = tmp_path / "unrelated_checkout"
    forbidden_checkout.mkdir()
    evidence_dir = tmp_path / "mcp_evidence"

    result = run_installed_mcp_smoke(
        forbidden_root=forbidden_checkout,
        app_spec="arraypipe.mcp.kernel_smoke_app:ArrayPipeKernelSmokeApp",
        evidence_directory=evidence_dir,
    )
    assert result.health_status == "ok"
    assert result.application_name == "arraypipe"
    assert result.mcp_surface_profile == "desktop"
    assert result.mcp_tool_count > 0
    assert result.full_surface_tool_count >= result.mcp_tool_count
    assert "arraypipe_add_datasets" in result.headless_execution_tools
    assert (evidence_dir / "mcp-smoke.json").is_file()


def test_checkout_origin_guard_and_qt_app_resolver_and_config_projection(
    tmp_path: Path,
) -> None:
    checkout_root = tmp_path / "checkout"
    pkg_file = checkout_root / "src" / "demo" / "__init__.py"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_text("", encoding="utf-8")
    with pytest.raises(AssertionError, match="source checkout"):
        assert_not_source_checkout_import(
            package_path=pkg_file,
            forbidden_root=checkout_root,
        )

    qt_cls = resolve_qt_app_class("arraypipe.qt.app:ArrayPipeQtApp")
    assert qt_cls.__name__ == "ArrayPipeQtApp"
    assert INSTALLED_GUI_SMOKE_TIMING.subprocess_timeout_seconds == 630.0

    activate_default_kernel_smoke()
    expanded = expand_config_reference_directives(
        (".. arraypipe-config-reference:: PipelineConfig",)
    )
    assert any("PipelineConfig" in line for line in expanded)


def test_importing_smoke_modules_preserves_preactivated_application() -> None:
    class DownstreamSmokeTestApp(Application):
        name = "downstream_smoke_test"
        display_name = "Downstream Smoke Test"
        version = "0.1.0"
        distribution = InstalledDistribution("arraypipe")
        zmq_config = kernel_smoke_mod.ArrayPipeSmokeZMQConfig()
        mcp_module_name = "arraypipe.mcp"
        function_library_package = "arraypipe.mcp"
        native_function_package = "arraypipe.mcp"
        execution_launcher_module = "arraypipe.mcp"

    class DownstreamSmokeRegistry(ApplicationFunctionRegistry):
        pass

    try:
        DownstreamSmokeTestApp.activate()
        importlib.reload(kernel_smoke_mod)
        importlib.reload(mcp_smoke_mod)
        importlib.reload(qt_smoke_mod)
        assert Application.active() is DownstreamSmokeTestApp
        reg = DownstreamSmokeRegistry()
        assert "arraypipe" in reg.module_patterns
        assert reg.owns_module("arraypipe.mcp.server")
        parsed = qt_smoke_mod.build_parser(
            default_app_spec="arraypipe.mcp.kernel_smoke_app:ArrayPipeKernelSmokeApp",
            default_qt_app_spec="arraypipe.qt.app:ArrayPipeQtApp",
        ).parse_args(
            ["--forbid-import-root", "/tmp/no-src", "--evidence-directory", "/tmp/ev"]
        )
        assert parsed.qt_app == "arraypipe.qt.app:ArrayPipeQtApp"
    finally:
        activate_default_kernel_smoke()
