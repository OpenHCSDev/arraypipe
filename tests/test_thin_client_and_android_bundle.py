"""Verify thin-client PipelineConfig declaration stratum loads without numpy, torch, jax, or zmq."""

from __future__ import annotations

import subprocess
import sys


def test_pipeline_config_imports_cold_without_heavy_runtime_backends() -> None:
    probe = "\n".join(
        (
            "import sys",
            "from arraypipe.config.pipeline_config import PipelineConfig",
            "cfg = PipelineConfig()",
            "assert cfg is not None",
            "for forbidden in ('numpy', 'torch', 'jax', 'zmq'):",
            "    assert forbidden not in sys.modules, f'{forbidden} imported at declaration time'",
        )
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
