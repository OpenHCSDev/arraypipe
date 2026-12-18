"""Restore two required raw-value/row boundary algorithms, not compatibility forwards."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    GitModuleSource, PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement,
    run_codemod,
)


def historical_function(root: Path, relative: str, name: str) -> str:
    module = GitModuleSource(str(root), '948c2a0', relative).parsed_module()
    node, = (node for node in module.module.body
             if isinstance(node, ast.FunctionDef) and node.name == name)
    start = min((node.lineno, *(item.lineno for item in node.decorator_list)))
    return ''.join(module.source.splitlines(keepends=True)[start - 1:node.end_lineno]).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cells = 'src/arraypipe/equivalence/cells.py'
    rows = 'src/arraypipe/measurements/measurement_row_values.py'
    numeric = historical_function(root, cells, 'measurement_numeric_runtime_value')
    long_form = historical_function(root, rows, 'measurement_row_has_long_form_measurement_fields')
    operations = (
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(root / cells)),
            rationale='Raw measurement numeric projection parses str(value) before rounding. The current scalar-signature boundary canonicalizes NumPy scalars first and erases signed zero, so it cannot supply this required answer. Restore the real parser/rounding body with NaN rejection and infinity retention, not a wrapper around a different operation.',
            replacements=(SourceTextReplacement(
                'def _runtime_numeric_cell_signature(', numeric + '\n\n\ndef _runtime_numeric_cell_signature(',
            ),),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(root / rows)),
            rationale='Long-form row admission requires both a feature-name and value field, including normalized aliases. The existing object-identity predicate and normalized-name lookup alone do not supply that decision. This is the external mapping layout boundary, restored from its immutable required algorithm.',
            replacements=(
                SourceTextReplacement('    MeasurementRowAxisField,\n', '    MeasurementRowAxisField,\n    MeasurementRowValueField,\n'),
                SourceTextReplacement('@lru_cache(maxsize=32768)\ndef normalized_measurement_row_fields(',
                                      long_form + '\n\n\n@lru_cache(maxsize=32768)\ndef normalized_measurement_row_fields('),
            ),
        ),
    )
    result = run_codemod(operations, paths=root / 'src', auto_context=False,
                         apply=args.apply, max_seconds=120)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
