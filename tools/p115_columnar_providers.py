"""Restore required columnar providers and remove the inlined getter copy."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitModuleSource, PatchTargetOperation, SourceRewriteTarget,
    SourceTextReplacement, run_codemod,
)
from nominal_refactor_advisor.refactors.adopt_mixin import AdoptMixinOperation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
path = root / 'src/arraypipe/payload/runtime_tabular_values.py'
before = GitModuleSource(str(root), '948c2a0', 'src/arraypipe/payload/runtime_tabular_values.py').parsed_module()
required = ('FieldsColumnarRows', 'FieldsStoredColumnsRows')
providers = []
for name in required:
    nodes = [node for node in before.module.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(nodes) != 1:
        raise RuntimeError(f'Not one historical provider: {name}')
    source = ast.get_source_segment(before.source, nodes[0])
    if source is None:
        raise RuntimeError(f'No historical provider source: {name}')
    providers.append(source)
marker = '@dataclass(slots=True)\nclass FilteredColumnarRows'
restore = PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(path)),
    rationale='Restore the field-reading provider and its stored-column intersection required by columnar measurement consumers; the surviving FilteredColumnarRows inlined that provider.',
    replacements=(SourceTextReplacement(marker, '\n\n\n'.join(providers) + '\n\n\n' + marker),),
)
adopt = AdoptMixinOperation(
    target=SourceRewriteTarget(file_path=str(path), qualname='FieldsStoredColumnsRows'),
    adopters=(SourceRewriteTarget(file_path=str(path), qualname='FilteredColumnarRows'),),
    drop_members=('fields',),
)
prune = PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(path), qualname='FilteredColumnarRows'),
    rationale='The stored-fields provider already supplies both direct bases. The configuration-schema __bases__ reader receives only declared configuration types, not columnar payloads; retain its domain trace and real schema/row consumer receipts alongside this targeted source patch, not a native base-drop claim.',
    replacements=(SourceTextReplacement(
        'class FilteredColumnarRows(FieldsStoredColumnsRows, StoredColumnsMixin, ColumnarRows):',
        'class FilteredColumnarRows(FieldsStoredColumnsRows):',
    ),),
)
result = run_codemod((restore, adopt, prune), paths=root / 'src', auto_context=False,
                     apply=args.apply, max_seconds=180)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
