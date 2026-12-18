"""Factor the surviving grid wire fields back into their shared provider."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import SourceRewriteTarget, run_codemod
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
path = root / 'src/arraypipe/measurements/runtime_spatial_grid.py'
operation = ExtractMixinOperation.from_sources(
    sources=(SourceRewriteTarget(file_path=str(path), qualname='_SpatialGridWirePayload'),),
    member_names=('x_spacing', 'y_spacing', 'ordering'),
    mixin_name='SpatialGridSpacingFields',
    docstring='Shared rectangular spatial-grid spacing and ordering fields.',
)
result = run_codemod(operation, paths=root / 'src', auto_context=False,
                     apply=args.apply, max_seconds=180)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
