"""Architectural layer boundary invariants for the 4-layer decomposition."""

from __future__ import annotations

import ast
import math

import pytest

from arraypipe.model_training.brier_prior import xlogy
from arraypipe.model_training.foreign_types import (
    MISSING_KEY,
    parse_optional_int,
    require_mapping_key,
)
import pathlib

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "arraypipe"

L1_KERNEL = frozenset({
    "application",
    "artifact_store",
    "artifacts",
    "axes",
    "callable",
    "components",
    "config",
    "context",
    "dataset_sources",
    "debug",
    "execution",
    "pipeline",
    "progress",
    "registry",
    "steps",
    "util",
})

L2_SHELL = frozenset({
    "agent",
    "authoring",
    "desktop",
    "mcp",
    "qt",
    "runtime",
    "session",
})

L3_ARRAY = frozenset({
    "array_artifacts",
    "array_callable",
    "array_pipeline",
    "array_steps",
    "backends",
    "equivalence",
    "io",
    "materialization",
    "measurements",
    "memory",
    "microscopy",
    "object_labels",
    "orchestrator",
    "payload",
    "source",
    "spatial_graphs",
    "spatial_grids",
    "storage",
    "tables",
})

L4_TRAINING = frozenset({"model_training"})

HEAVY_DOMAIN_LIBS = frozenset({
    "arraybridge",
    "cupy",
    "imageio",
    "numba",
    "numpy",
    "pandas",
    "safetensors",
    "scipy",
    "skimage",
    "tifffile",
    "torch",
    "transformers",
    "triton",
})


def _iter_imported_modules(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
    return modules


P115_BOUNDED_L1_IMPORTS = frozenset({
    ("config/dtype_config.py", "arraybridge.decorators"),
    ("config/dtype_config.py", "arraypipe.payload.runtime_plane_projection"),
    ("dataset_sources/source_bindings_source.py", "arraypipe.io.virtual_workspace_metadata_schema"),
    ("dataset_sources/source_bindings_source.py", "arraypipe.source.source_binding_workspace"),
    ("dataset_sources/source_bindings_source.py", "arraypipe.source.source_workspace_projection"),
    ("dataset_sources/source_bindings_source.py", "arraypipe.source.workspace_metadata"),
    ("execution/input_workspace.py", "arraypipe.io.pipeline_document"),
})


def test_l1_kernel_has_no_upward_or_heavy_imports() -> None:
    """All 16 L1_kernel subpackages stay pure outside bounded P115 declarations."""
    forbidden_subpackages = L2_SHELL | L3_ARRAY | L4_TRAINING
    violations: list[tuple[str, str]] = []
    for subpackage in sorted(L1_KERNEL):
        pkg_dir = SRC_ROOT / subpackage
        if not pkg_dir.exists():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            rel = py_file.relative_to(SRC_ROOT).as_posix()
            for mod in _iter_imported_modules(py_file):
                if (rel, mod) in P115_BOUNDED_L1_IMPORTS:
                    continue
                parts = mod.split(".")
                if parts[0] in HEAVY_DOMAIN_LIBS:
                    violations.append((rel, mod))
                elif parts[0] == "arraypipe" and len(parts) > 1 and parts[1] in forbidden_subpackages:
                    violations.append((rel, mod))
    assert not violations, f"L1_kernel boundary violations: {violations}"


def test_l4_training_has_no_l3_array_or_heavy_imports() -> None:
    """L4_training (model_training) must stay pure of L3_array and heavy libs."""
    violations: list[tuple[str, str]] = []
    pkg_dir = SRC_ROOT / "model_training"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = str(py_file.relative_to(SRC_ROOT))
        for mod in _iter_imported_modules(py_file):
            parts = mod.split(".")
            if parts[0] in HEAVY_DOMAIN_LIBS:
                violations.append((rel, mod))
            elif parts[0] == "arraypipe" and len(parts) > 1 and parts[1] in L3_ARRAY:
                violations.append((rel, mod))
    assert not violations, f"L4_training boundary violations: {violations}"



L2_CLEAN_SHELL_SUBPACKAGES = ("authoring", "desktop", "mcp", "session")
PURE_ARRAY_SUBPACKAGES = {
    "array_artifacts",
    "backends",
    "equivalence",
    "materialization",
    "measurements",
    "memory",
    "microscopy",
    "object_labels",
    "payload",
    "source",
    "spatial_graphs",
    "spatial_grids",
    "storage",
    "tables",
}


def test_l2_clean_shell_has_no_pure_array_imports() -> None:
    violations: list[str] = []
    for subpkg in L2_CLEAN_SHELL_SUBPACKAGES:
        for py_file in sorted((SRC_ROOT / subpkg).rglob("*.py")):
            for mod in _iter_imported_modules(py_file):
                if mod.startswith("arraypipe."):
                    target = mod.split(".")[1]
                    if target in PURE_ARRAY_SUBPACKAGES:
                        violations.append(f"{py_file.relative_to(SRC_ROOT)} -> {mod}")
    assert not violations, "L2 clean shell imports PURE_ARRAY:\n" + "\n".join(violations)




def test_l2_remaining_shell_scopes_stay_bounded() -> None:
    """Lock non-dataset agent, non-viewer/observation runtime, and non-source qt at 0 PURE_ARRAY."""
    violations: list[str] = []
    # 1. agent/ outside dataset inspection/streaming & artifact-plan source projection -> 0 PURE_ARRAY
    agent_source_allowed = (
        "agent/services/dataset_",
        "agent/dto/dataset_inspection",
        "agent/services/artifact_plan_inspection_summary.py",
    )
    for py_file in sorted((SRC_ROOT / "agent").rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT).as_posix()
        if rel.startswith(agent_source_allowed):
            continue
        for mod in _iter_imported_modules(py_file):
            if mod.startswith("arraypipe.") and mod.split(".")[1] in PURE_ARRAY_SUBPACKAGES:
                violations.append(f"{rel} -> {mod}")
    # 2. runtime/ outside viewer/ and zmq_execution_observation.py -> 0 PURE_ARRAY
    for py_file in sorted((SRC_ROOT / "runtime").rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT).as_posix()
        if rel.startswith("runtime/viewer/") or rel == "runtime/zmq/zmq_execution_observation.py":
            continue
        for mod in _iter_imported_modules(py_file):
            if mod.startswith("arraypipe.") and mod.split(".")[1] in PURE_ARRAY_SUBPACKAGES:
                violations.append(f"{rel} -> {mod}")
    # 3. qt/ -> 0 non-source PURE_ARRAY
    non_source_pure = PURE_ARRAY_SUBPACKAGES - {"source"}
    for py_file in sorted((SRC_ROOT / "qt").rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT).as_posix()
        for mod in _iter_imported_modules(py_file):
            if mod.startswith("arraypipe.") and mod.split(".")[1] in non_source_pure:
                violations.append(f"{rel} -> {mod}")
    assert not violations, "L2 bounded-scope PURE_ARRAY violations:\n" + "\n".join(violations)


if __name__ == "__main__":
    test_l1_kernel_has_no_upward_or_heavy_imports()
    test_l4_training_has_no_l3_array_or_heavy_imports()
    test_l2_clean_shell_has_no_pure_array_imports()
    test_l2_remaining_shell_scopes_stay_bounded()
    print("ALL LAYER BOUNDARY INVARIANTS PASSED")


def test_l4_training_has_zero_typing_any() -> None:
    violations: list[str] = []
    for py_file in sorted((SRC_ROOT / "model_training").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "Any":
                violations.append(f"{py_file.relative_to(SRC_ROOT)}:{getattr(node, 'lineno', 0)}")
            elif isinstance(node, ast.Attribute) and node.attr == "Any":
                violations.append(f"{py_file.relative_to(SRC_ROOT)}:{getattr(node, 'lineno', 0)}")
    assert not violations, f"typing.Any is banned in L4_training: {violations}"


def test_l4_foreign_types_and_brier_helpers() -> None:
    assert parse_optional_int(7) == 7
    assert parse_optional_int(" 42 ") == 42
    assert parse_optional_int(True) is None
    assert parse_optional_int("nan") is None
    assert require_mapping_key("ok", "k") == "ok"
    with pytest.raises(KeyError):
        require_mapping_key(MISSING_KEY, "missing_k")
    assert xlogy(0.0, 0.0) == 0.0
    assert math.isclose(xlogy(2.0, math.e), 2.0)


def test_linear_probe_lr_floor_polymorphic_override() -> None:
    import ast
    from arraypipe.model_training.brier_prior import (
        CHANCE_BRIER_ERROR,
        LinearProbeLrFloorCapability,
    )
    from arraypipe.model_training.foreign_types import (
        foreign_exact_check,
        foreign_instance_check,
    )

    class ScaledSenseProbe(LinearProbeLrFloorCapability):
        @classmethod
        def derived_linear_probe_lr(
            cls,
            *,
            backbone_lr: float = 0.0,
            hidden_size: int | None = None,
            feature_sq_norm: float | None = None,
            feature_l1_norm: float | None = None,
        ) -> float:
            return (CHANCE_BRIER_ERROR / 2.0) * super().derived_linear_probe_lr(
                backbone_lr=backbone_lr,
                hidden_size=hidden_size,
                feature_sq_norm=feature_sq_norm,
                feature_l1_norm=feature_l1_norm,
            )

    base_probe = LinearProbeLrFloorCapability()
    scaled_probe = ScaledSenseProbe()
    assert scaled_probe.derived_linear_probe_lr(hidden_size=64) == 0.125 * base_probe.derived_linear_probe_lr(hidden_size=64)
    assert scaled_probe.calibration_head_lr(1e-5, hidden_size=64) < base_probe.calibration_head_lr(1e-5, hidden_size=64)
    assert scaled_probe.resolved_lr_scale(1e-5, hidden_size=64) < base_probe.resolved_lr_scale(1e-5, hidden_size=64)
    assert base_probe.adamw_calibration_lr_cap(hidden_size=64) == CHANCE_BRIER_ERROR / 64.0

    is_def = foreign_instance_check(ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    is_coll = foreign_exact_check(ast.Tuple, ast.List, ast.Set)
    tree = ast.parse("def f(): return [1, 2]")
    fn = tree.body[0]
    assert is_def(fn)
    assert fn.name == "f"
    ret = fn.body[0]
    assert isinstance(ret, ast.Return) and ret.value is not None
    assert is_coll(ret.value)
    assert len(ret.value.elts) == 2
