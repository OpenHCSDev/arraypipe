"""Architectural layer boundary invariants for the 4-layer decomposition."""

from __future__ import annotations

import ast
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


def test_l1_kernel_has_no_upward_or_heavy_imports() -> None:
    """All 16 L1_kernel subpackages must stay pure of L2, L3, L4, and heavy libs."""
    forbidden_subpackages = L2_SHELL | L3_ARRAY | L4_TRAINING
    violations: list[tuple[str, str]] = []
    for subpackage in sorted(L1_KERNEL):
        pkg_dir = SRC_ROOT / subpackage
        if not pkg_dir.exists():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            rel = str(py_file.relative_to(SRC_ROOT))
            for mod in _iter_imported_modules(py_file):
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


if __name__ == "__main__":
    test_l1_kernel_has_no_upward_or_heavy_imports()
    test_l4_training_has_no_l3_array_or_heavy_imports()
    test_l2_clean_shell_has_no_pure_array_imports()
    print("ALL LAYER BOUNDARY INVARIANTS PASSED")
