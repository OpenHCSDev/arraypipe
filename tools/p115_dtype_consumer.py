"""Repair the generated lazy dependency missed by the native dtype extraction."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    operation = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(root / 'src/arraypipe/array_steps/function_step.py')),
        rationale='FunctionStep constructs the generated lazy dtype config; consume its new owner directly. Native extraction missed this generated dependency (actual e3965bd3). No alias or scientific parameter change.',
        replacements=(SourceTextReplacement(
            'from arraypipe.config.dtype_config import DtypeConfig',
            'from arraypipe.config.dtype_config import DtypeConfig, LazyDtypeConfig',
        ),),
    )
    result = run_codemod((operation,), paths=root / 'src', auto_context=False,
                         apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
