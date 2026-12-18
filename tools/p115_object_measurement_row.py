"""Restore the required nominal, field-owning object measurement row."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitModuleSource, PatchTargetOperation, SourceRewriteTarget,
    SourceTextReplacement, run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    relative = 'src/arraypipe/measurements/object_label_measurement_values.py'
    before = GitModuleSource(str(root), '948c2a0', relative).parsed_module()
    nodes = tuple(node for node in before.module.body
                  if isinstance(node, ast.ClassDef) and node.name == 'ObjectMeasurementValueRow')
    if len(nodes) != 1:
        raise RuntimeError('The historical row must have one declaration')
    node = nodes[0]
    first_line = min((node.lineno, *(item.lineno for item in node.decorator_list)))
    declaration = ''.join(before.source.splitlines(keepends=True)[first_line - 1:node.end_lineno]).rstrip()
    marker = '@dataclass(frozen=True)\nclass ObjectLabelMeasurementValues:'
    operation = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(root / relative)),
        rationale='The authored transport fixture inherits object_label/feature_name/result_value into its frozen HelperRow constructor and preserves that nominal membership through pickle. Current ObjectLabelMeasurementValues owns aligned numeric vectors, not this row; mapping readers supply no inherited constructor. No current indexed result_value declaration exists. Restore the actual three-field frozen provider, not an alias, adapter or scientific-body change.',
        replacements=(SourceTextReplacement(marker, declaration + '\n\n\n' + marker),),
    )
    result = run_codemod(operation, paths=root / 'src', auto_context=False,
                         apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
