"""Bind the native viewer summary's shape-bound annotation to its declaration."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--consumer-root', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / 'src/arraypipe/runtime/viewer/viewer_payload_summary.py'
    operation = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target)),
        rationale='ViewerPayloadSummary declares ViewerShapeCoordinateBounds in its real runtime-validated field annotation. The class now lives in the already-imported viewer_array_summary module; bind that declaration, without a proxy, string rewrite or softened validator.',
        replacements=(SourceTextReplacement(
            'from arraypipe.runtime.viewer.viewer_array_summary import ViewerArrayStatistics, ViewerArrayValueSummary',
            'from arraypipe.runtime.viewer.viewer_array_summary import (\n'
            '    ViewerArrayStatistics, ViewerArrayValueSummary, ViewerShapeCoordinateBounds,\n'
            ')',
        ),),
    )
    consumer = args.consumer_root / 'tests/integration/test_compiled_artifact_inspection.py'
    record = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(consumer)),
        rationale='The current ZMQCompilationResult owns a CompiledInvocation, not a bare bundle. Migrate the sole stale constructor in source/tools/tests to the same CompiledBundleInvocation construction used by the production compilation request.',
        replacements=(
            SourceTextReplacement(
                'from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient',
                'from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient\n'
                'from arraypipe.orchestrator.compiled_invocation import CompiledBundleInvocation',
            ),
            SourceTextReplacement(
                'ZMQCompilationResult(\n                execution_bundle=bundle,\n            )',
                'ZMQCompilationResult(\n                invocation=CompiledBundleInvocation(bundle),\n            )',
            ),
        ),
    )
    result = run_codemod((operation, record), paths=(target, root / 'src', consumer),
                         auto_context=False, apply=args.apply, max_seconds=90)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
