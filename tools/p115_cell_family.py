"""Give comparison cells their missing/numeric behavior and migrate typed consumers."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    CodemodPlanDocument, CodemodPlanSequence, DeleteTargetOperation,
    PatchTargetOperation, RefactorRecipe, SourceRewriteTarget, SourceTextReplacement,
    run_codemod,
)
from nominal_refactor_advisor.refactors.expression_pattern import ReplaceExpressionPatternOperation


CELL_FAMILY = '''@dataclass(frozen=True, slots=True)
class RuntimeCellSignature(KeyedAutoRegistry, registry_key="wire_kind"):
    """One comparison cell; concrete members own missing and numeric semantics."""

    value: str
    wire_kind: ClassVar[str]

    @property
    def sort_key(self) -> tuple[str, str]:
        return (self.wire_kind, self.value)

    def to_cache_payload(self) -> tuple[str, str]:
        return (self.wire_kind, self.value)

    @classmethod
    def from_cache_payload(cls, payload: object) -> RuntimeCellSignature:
        kind, value = payload  # type: ignore[misc]
        member = cls.named(str(kind))
        if member is None:
            raise ValueError(f"Unknown runtime cell kind {kind!r}")
        return member(str(value))

    @abstractmethod
    def is_missing(self) -> bool:
        """Whether this comparison cell represents an absent measurement."""

    def numeric_value(self) -> float | None:
        return None

    def finite_numeric_value(self) -> float | None:
        return None

    def strict_finite_numeric_value(self) -> float | None:
        return None

    def is_nonfinite_number(self) -> bool:
        return False

    def supports_numeric_identity(self) -> bool:
        return False

    def text_value(self) -> str | None:
        return None


class EmptyCellSignature(RuntimeCellSignature):
    """Empty comparison cell."""

    __slots__ = ()
    wire_kind = "empty"

    def is_missing(self) -> bool:
        return True


class NumberCellSignature(RuntimeCellSignature):
    """Numeric comparison cell, retaining NaN, infinity and strict conversions."""

    __slots__ = ()
    wire_kind = "number"

    def is_missing(self) -> bool:
        try:
            return math.isnan(float(self.value))
        except ValueError:
            return False

    def numeric_value(self) -> float | None:
        value = float(self.value)
        return None if math.isnan(value) else value

    def strict_finite_numeric_value(self) -> float | None:
        value = float(self.value)
        return value if math.isfinite(value) else None

    def finite_numeric_value(self) -> float | None:
        try:
            return self.strict_finite_numeric_value()
        except ValueError:
            return None

    def is_nonfinite_number(self) -> bool:
        try:
            return not math.isfinite(float(self.value))
        except ValueError:
            return False

    def supports_numeric_identity(self) -> bool:
        return True


class TextCellSignature(RuntimeCellSignature):
    """Text comparison cell, including text that merely spells a numeric token."""

    __slots__ = ()
    wire_kind = "text"

    def is_missing(self) -> bool:
        return False

    def text_value(self) -> str:
        return self.value
'''


def declaration_source(source: str, name: str) -> str:
    node, = (node for node in ast.parse(source).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    start = min((node.lineno, *(item.lineno for item in node.decorator_list)))
    return ''.join(source.splitlines(keepends=True)[start - 1:node.end_lineno]).rstrip('\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consumer-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cells = root / 'src/arraypipe/equivalence/cells.py'
    features = root / 'src/arraypipe/equivalence/measurement_features.py'
    runtime = args.consumer_root / 'benchmark/equivalence/runtime.py'
    facts = args.consumer_root / 'benchmark/equivalence/measurement_facts.py'
    rows = args.consumer_root / 'benchmark/equivalence/measurement_rows.py'
    source = cells.read_text()
    replacements = [
        SourceTextReplacement('from enum import Enum', 'from enum import Enum\nfrom abc import abstractmethod\nfrom typing import ClassVar\nfrom arraypipe.registry import KeyedAutoRegistry'),
        SourceTextReplacement(declaration_source(source, 'RuntimeCellSignature'), CELL_FAMILY),
        SourceTextReplacement('RuntimeCellSignature(RuntimeCellValueKind.EMPTY, "")', 'EmptyCellSignature("")'),
        SourceTextReplacement('RuntimeCellSignature(RuntimeCellValueKind.TEXT, text)', 'TextCellSignature(text)'),
        SourceTextReplacement('RuntimeCellSignature(RuntimeCellValueKind.NUMBER, "nan")', 'NumberCellSignature("nan")'),
        SourceTextReplacement('RuntimeCellSignature(\n            RuntimeCellValueKind.NUMBER,\n            "inf" if numeric > 0 else "-inf",\n        )', 'NumberCellSignature("inf" if numeric > 0 else "-inf")'),
        SourceTextReplacement('RuntimeCellSignature(\n        RuntimeCellValueKind.NUMBER,\n        repr(0.0 if rounded == 0 else rounded),\n    )', 'NumberCellSignature(repr(0.0 if rounded == 0 else rounded))'),
        SourceTextReplacement('RuntimeCellSignature(\n                RuntimeCellValueKind.EMPTY if not text else RuntimeCellValueKind.TEXT,\n                text,\n            )', '(EmptyCellSignature(text) if not text else TextCellSignature(text))'),
        SourceTextReplacement('RuntimeCellSignature(\n            RuntimeCellValueKind.TEXT,\n            f"array:{dtype}:{\'x\'.join(str(axis) for axis in shape)}:{digest}",\n        )', 'TextCellSignature(f"array:{dtype}:{\'x\'.join(str(axis) for axis in shape)}:{digest}")'),
        SourceTextReplacement('RuntimeCellSignature(\n            RuntimeCellValueKind.TEXT,\n            f"{type(value).__name__}:{value_digest.hexdigest()}",\n        )', 'TextCellSignature(f"{type(value).__name__}:{value_digest.hexdigest()}")'),
    ]
    cell_change = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(cells)), replacements=tuple(replacements),
        rationale='The three signature cases already define distinct required answers. Preserve their cache tags/order/equality partitions while putting missing, strict/lenient numeric and text behavior on the actual members. No enum, missing-strategy roster, facade or copied consumer dispatch remains.',
    )
    paths = (root / 'src', args.consumer_root / 'benchmark')
    all_files = tuple(str(path) for folder in paths for path in folder.rglob('*.py'))
    calls = tuple(ReplaceExpressionPatternOperation(
        pattern_source=before, replacement_source=after, file_paths=all_files,
        rationale='Move the existing cell policy to the nominal cell without changing NaN/infinity/error semantics or evaluating the operand twice.',
    ) for before, after in (
        ('finite_signature_number($VALUE)', '$VALUE.finite_numeric_value()'),
        ('_finite_signature_number($VALUE)', '$VALUE.finite_numeric_value()'),
        ('_signature_is_nonfinite_number($VALUE)', '$VALUE.is_nonfinite_number()'),
        ('_finite_numeric_runtime_cell_value($VALUE)', '$VALUE.strict_finite_numeric_value()'),
        ('cell_signature_numeric_value($VALUE)', '$VALUE.numeric_value()'),
        ('RuntimeCellMissingStrategy.for_kind($VALUE.kind).is_missing($VALUE)', '$VALUE.is_missing()'),
        ('$VALUE.kind is not RuntimeCellValueKind.NUMBER', 'not $VALUE.supports_numeric_identity()'),
    ))
    runtime_change = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(runtime), qualname='_decode_embedded_png_thumbnail'),
        rationale='PNG decoding is the external byte boundary: ask the cell for text, then retain the existing string/base64/PNG validation.',
        replacements=(
            SourceTextReplacement('    if signature.kind is not RuntimeCellValueKind.TEXT or not isinstance(\n        signature.value, str\n    ):\n        return None\n    try:\n        raw_bytes = base64.b64decode(signature.value, validate=True)',
                                  '    text = signature.text_value()\n    if not isinstance(text, str):\n        return None\n    try:\n        raw_bytes = base64.b64decode(text, validate=True)'),
        ),
    )
    runtime_enum_import = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(runtime)),
        rationale='Remove the enum import after both runtime numeric and text consumers migrate.',
        replacements=(SourceTextReplacement('    RuntimeCellValueKind,\n', ''),),
    )
    retire_enum_import = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(cells)),
        rationale='Retire the old tag enum only after all original consumers have migrated in projected source; no intermediate state is written.',
        replacements=(SourceTextReplacement('from enum import Enum\n', ''),),
    )
    deletes = tuple(DeleteTargetOperation(target=SourceRewriteTarget(file_path=str(path), qualname=name))
                    for path, name in ((cells, 'RuntimeCellValueKind'),
                                       (features, 'finite_signature_number'),
                                       (features, '_signature_is_nonfinite_number'),
                                       (runtime, '_finite_numeric_runtime_cell_value')))
    plan = CodemodPlanSequence.compose((
        CodemodPlanDocument(recipes=(RefactorRecipe(recipe_id='cell-behavior-owners', operations=(cell_change,)),)),
        *(CodemodPlanDocument(recipes=(RefactorRecipe(
            recipe_id=f'cell-consumer-shape-{index}', operations=(operation,),
        ),)) for index, operation in enumerate(calls)),
        CodemodPlanDocument(recipes=(RefactorRecipe(recipe_id='cell-retire-dispatch', operations=(runtime_change, runtime_enum_import, retire_enum_import, *deletes)),)),
    ))
    result = run_codemod(plan, paths=paths, auto_context=False, apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
