"""Retain one launch's transport namespace through observation and close."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
    run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "src/arraypipe"
    client = source / "runtime/zmq/zmq_execution_client.py"
    service = source / "agent/services/runtime_server_service.py"
    operations = [
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(client), qualname="ExecutionRuntimeLaunchPlan"),
            rationale="The admitted launch owns a captured native transport configuration; later callers cannot select a new namespace through HOME or the active application.",
            replacements=(
                SourceTextReplacement(
                    "    registry_cache_dir: Path\n    transport_write_paths:",
                    "    registry_cache_dir: Path\n    transport_config: RetainedSocketRootConfig\n    transport_write_paths:",
                ),
                SourceTextReplacement(
                    "        application = Application.active()\n",
                    "        application = Application.active()\n        transport_config = RetainedSocketRootConfig.capture(config)\n",
                ),
                SourceTextReplacement("endpoint.port_pair(config).ports", "endpoint.port_pair(transport_config).ports"),
                SourceTextReplacement("declaration.socket_path(port, config)", "declaration.socket_path(port, transport_config)"),
                SourceTextReplacement(
                    '            registry_cache_dir=get_cache_file_path("", create=False),\n',
                    '            registry_cache_dir=get_cache_file_path("", create=False),\n            transport_config=transport_config,\n',
                ),
                SourceTextReplacement("declaration.startup_lock_path(port, config)", "declaration.startup_lock_path(port, transport_config)"),
                SourceTextReplacement(
                    "        return (\n            self.runtime_dir,\n",
                    "        return (\n            self.transport_config.namespace_root,\n            self.runtime_dir,\n",
                ),
                SourceTextReplacement(
                    "        self.runtime_dir.mkdir(parents=True, exist_ok=True)\n",
                    "        self.transport_config.require_launch_config(config)\n"
                    "        self.runtime_dir.mkdir(parents=True, exist_ok=True)\n",
                ),
                SourceTextReplacement(
                    "        server_config = replace(\n            config,\n",
                    "        server_config = replace(\n            self.transport_config,\n",
                ),
            ),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(service), qualname="RuntimeServerService.observe_bootstrap"),
            rationale="Observe the retained child's namespace without changing the caller's environment.",
            replacements=(
                SourceTextReplacement("        handle = request.handle\n", "        handle = request.handle\n        config = handle.launch_plan.transport_config\n"),
                SourceTextReplacement("handle.connection.transport_endpoint(self._config)", "handle.connection.transport_endpoint(config)"),
                SourceTextReplacement("                self._config, timeout_ms=self._config.server_info_timeout_ms\n", "                config, timeout_ms=config.server_info_timeout_ms\n"),
            ),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(service), qualname="RuntimeServerService.close_bootstrap"),
            rationale="Close retains native two-reservation process ownership and validates reprojected writes in the retained namespace, not the caller's HOME.",
            replacements=(
                SourceTextReplacement(
                    "        config = replace(self._config, server_host=handle.connection.host)\n",
                    "        config = handle.launch_plan.transport_config\n",
                ),
                SourceTextReplacement(
                    "        # Resolve actual transport writes in THIS launch environment, not only\n"
                    "        # the caller's serialized plan. Never let a forged path admit a lock.\n",
                    "        # Reproject native writes from the retained configuration before\n"
                    "        # admission; native reservations still prove the exact process owner.\n",
                ),
            ),
        ),
    ]
    result = run_codemod(
        operations,
        paths=(root / "src", args.consumer / "openhcs"),
        auto_context=False,
        apply=args.apply,
        max_seconds=180,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
