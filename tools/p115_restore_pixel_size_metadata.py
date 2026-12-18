"""Restore the required spacing-derived image metadata provider, without an alias."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitModuleSource,
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
    run_codemod,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
before = GitModuleSource(
    str(root), '948c2a0', 'src/arraypipe/dataset_sources/interfaces.py',
).parsed_module()
providers = tuple(
    node for node in before.module.body
    if isinstance(node, ast.ClassDef) and node.name == 'GetPixelSizeMetadataHandler'
)
if len(providers) != 1:
    raise RuntimeError('Historical pixel-size provider is not uniquely declared')
provider = ast.get_source_segment(before.source, providers[0])
if provider is None:
    raise RuntimeError('Historical provider has no source segment')
marker = 'class DiskImageFileListingMetadataHandler(ImageMetadataHandler):'
operation = PatchTargetOperation(
    target=SourceRewriteTarget(
        file_path=str(root / 'src/arraypipe/source/image_metadata_interfaces.py'),
    ),
    rationale=(
        'Image metadata consumers need the spacing-derived physical scalar and common '
        'spacing methods. Restore their independently required provider beside the '
        'ImageMetadataHandler it inherits; do not re-export it through kernel interfaces.'
    ),
    replacements=(SourceTextReplacement(marker, provider + '\n\n\n' + marker),),
)
result = run_codemod(
    operation, paths=root / 'src', auto_context=False,
    apply=args.apply, max_seconds=180,
)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
