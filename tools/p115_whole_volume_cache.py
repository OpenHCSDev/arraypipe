"""Keep intrinsic image pixels whole when caching named main-flow outputs."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
    run_codemod,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--consumer', type=Path, required=True)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
operation = PatchTargetOperation(
    target=SourceRewriteTarget(
        file_path=str(root / 'src/arraypipe/payload/aligned_image_output_bundle.py'),
        qualname='ImageOutputBundle.projected_output_composition_mode',
    ),
    rationale=(
        'An intrinsic whole image owns its spatial planes. Only non-whole-image '
        'runtime slices are flattened when the producer caches named outputs; '
        'one whole image keeps its existing pixel rank and multiple named '
        'whole images retain the independent source-binding axis.'
    ),
    replacements=(SourceTextReplacement(
        '            payload.metadata.plane_axis.one_plane_per_runtime_slice\n',
        '            payload.metadata.plane_axis.one_plane_per_runtime_slice\n'
        '            and not payload.metadata.persists_whole_image()\n',
    ),),
)
result = run_codemod(
    (operation,), paths=(root / 'src', args.consumer / 'openhcs'),
    auto_context=False, apply=args.apply, max_seconds=180,
)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
