"""Migrate the two retired feature APIs to the actual name/key projection family."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    CodemodPlanDocument, CodemodPlanSequence, PatchTargetOperation, RefactorRecipe,
    SourceRewriteTarget, SourceTextReplacement, run_codemod,
)
from nominal_refactor_advisor.refactors.expression_pattern import ReplaceExpressionPatternOperation


CORE_METHOD = '''

    @lru_cache(maxsize=65536)
    def semantic_feature_and_source(self) -> tuple[str, str | None]:
        """Project the semantic core of these dialect-bound feature parts."""
        aggregate = RuntimeAggregateFeatureIdentity.from_parts(self.parts, self.dialect)
        if aggregate is not None:
            feature_name, source_name = type(self).from_feature_name(
                aggregate.feature_name, self.dialect,
                known_source_names=self.known_source_names,
            ).semantic_feature_and_source()
            feature_parts = tuple(part for part in feature_name.split('_') if part)
            if feature_parts:
                return '_'.join((aggregate.aggregate, *aggregate.object_name_parts, *feature_parts)), source_name
        projection = self.strip_category_prefix_for_core()
        direct_alias = self.dialect.feature_part_aliases().get(projection.parts)
        if direct_alias is not None:
            return '_'.join(direct_alias), None
        source_feature = projection.source_feature_name_and_source()
        if source_feature is not None:
            return source_feature
        parts, source_names = projection.source_qualifier_tokens()
        core_parts = type(self)(parts, self.dialect, self.known_source_names).semantic_core_parts()
        return '_'.join(core_parts), '__'.join(source_names) if source_names else None
'''

SCOPE_METHOD = '''

    @property
    def accepts_aggregate_feature_key(self) -> bool:
        """Sample and run rows can encode aggregate object features."""
        return self.is_sample or self.is_run
'''


def extend_class(path: Path, name: str, addition: str, rationale: str) -> PatchTargetOperation:
    source = path.read_text()
    node, = (node for node in ast.parse(source).body
             if isinstance(node, ast.ClassDef) and node.name == name)
    old = ast.get_source_segment(source, node)
    return PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(path), qualname=name),
        replacements=(SourceTextReplacement(old, old + addition.rstrip()),),
        rationale=rationale,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consumer-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    consumer = args.consumer_root / 'benchmark/equivalence/measurement_rows.py'
    parts = root / 'src/arraypipe/equivalence/relationships.py'
    scopes = root / 'src/arraypipe/measurements/measurement_declarations.py'
    owners = (
        extend_class(parts, 'RuntimeMeasurementNamePartsProjection', CORE_METHOD,
                     'The current dialect-bound name-parts object already owns aliases, source tokens and aggregate parsing. Put the complete semantic-core operation there instead of restoring three removed projection wrappers and a forwarding cache function.'),
        extend_class(scopes, 'MeasurementScope', SCOPE_METHOD,
                     'Aggregate admission is a capability of the declared scope, not a separate exact-cover policy table. Preserve the archived sample/run acceptance at that owner.'),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(consumer)),
            rationale='Import the real field-owning name/key family before native expression rewrites prune the retired projection/context imports.',
            replacements=(SourceTextReplacement(
                'from arraypipe.equivalence.measurement_key_projections import (',
                'from arraypipe.equivalence.feature_projection import (\n'
                '    RuntimeMeasurementFeatureProjection,\n'
                '    RuntimeLongFormMeasurementFeatureProjection,\n'
                '    RuntimeMeasurementNameProjection,\n'
                ')\n'
                'from arraypipe.equivalence.measurement_key_projections import (',
            ),),
        ),
    )
    calls = tuple(ReplaceExpressionPatternOperation(
        pattern_source=before, replacement_source=after,
        file_paths=(str(consumer),),
        rationale='Preserve all six evaluated context arguments, qualifier/source encoding and long-form suffix policy. The new class inherits the actual context fields; no context-forwarding wrapper or behavior flag survives.',
    ) for before, after in (
        ('RuntimeMeasurementFeatureKeyProjection(RuntimeMeasurementFeatureKeySourceContext($F, $S, $P, $Q, $N, $K), strip_subject_suffix=False).key()',
         'RuntimeLongFormMeasurementFeatureProjection($F, $S, policy=$P, qualifiers=$Q, source_name=$N, known_source_names=$K).key()'),
        ('RuntimeMeasurementFeatureKeyProjection(RuntimeMeasurementFeatureKeySourceContext($F, $S, $P, $Q, $N, $K)).key()',
         'RuntimeMeasurementFeatureProjection($F, $S, policy=$P, qualifiers=$Q, source_name=$N, known_source_names=$K).key()'),
        ('canonical_measurement_feature_name($FEATURE, $POLICY)',
         'RuntimeMeasurementNameProjection.from_feature_name($FEATURE, $POLICY, None, ()).project()[0]'),
    ))
    plan = CodemodPlanSequence.compose((
        CodemodPlanDocument(recipes=(RefactorRecipe(recipe_id='feature-projection-owners', operations=owners),)),
        *(CodemodPlanDocument(recipes=(RefactorRecipe(
            recipe_id=f'feature-projection-caller-{index}', operations=(operation,),
        ),)) for index, operation in enumerate(calls)),
    ))
    result = run_codemod(plan, paths=(root / 'src', consumer), auto_context=False,
                         apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
