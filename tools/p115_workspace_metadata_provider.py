"""Factor the surviving workspace metadata declaration into its shared provider."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import SourceRewriteTarget, run_codemod
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
operation = ExtractMixinOperation.from_sources(
    sources=(SourceRewriteTarget(
        file_path=str(root / 'src/arraypipe/source/workspace_format.py'),
        qualname='WorkspaceDatasetSource',
    ),),
    member_names=('metadata_handler', 'metadata_handler_class'),
    mixin_name='WorkspaceMetadataBackedSource',
    docstring='Shared metadata handler for workspace-backed dataset sources.',
    home_module='arraypipe.source.workspace_metadata',
)
consumer = root.with_name(root.name.removesuffix('--arraypipe') + '--openhcs')
result = run_codemod(operation, paths=(root / 'src', consumer / 'external/PolyStore/src'), auto_context=False,
                     apply=args.apply, max_seconds=180)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
