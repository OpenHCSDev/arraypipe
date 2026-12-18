"""Bind object-identity consumers to instance records and their declared-domain owner."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    CodemodPlanDocument, CodemodPlanSequence, PatchTargetOperation, RefactorRecipe,
    SourceRewriteTarget, SourceTextReplacement, run_codemod,
)
from nominal_refactor_advisor.refactors.expression_pattern import ReplaceExpressionPatternOperation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consumer-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    domain = root / 'src/arraypipe/object_labels/runtime_object_label_domains.py'
    source = domain.read_text()
    owner, = (node for node in ast.parse(source).body
              if isinstance(node, ast.ClassDef) and node.name == 'ObjectLabelDomainMetadataStrategy')
    old = ast.get_source_segment(source, owner)
    new = old + '''

    def declared_plane_domains(self) -> tuple[tuple[int, ...], ...]:
        """Return the bound label value's declared object IDs in measurement-plane order."""
        domain = self.object_label_domain()
        return domain.scope(self.value).plane_domains(domain=domain)
'''
    owner_change = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(domain), qualname=owner.name),
        rationale='Both retired dense-domain functions had this identical body. The existing nominal metadata strategy already owns the bound value and declared domain; its inherited method supplies every consumer without two forwarding functions.',
        replacements=(SourceTextReplacement(old, new.rstrip()),),
    )
    consumers = tuple(args.consumer_root / 'benchmark/equivalence' / name for name in (
        'exported_relationships.py', 'measurement_rows.py', 'object_label_measurements.py',
        'row_identity.py', 'runtime.py',
    ))
    imports = tuple(PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(path)),
        rationale='The new object_instances module contains the actual field-owning payload/plane key family and directed relationship/domain records; the retired object_instance_relationships module is not restored as a facade.',
        replacements=(SourceTextReplacement(
            'from arraypipe.object_labels.object_instance_relationships import ',
            'from arraypipe.object_labels.object_instances import ',
        ),),
    ) for path in consumers)
    measurements = args.consumer_root / 'benchmark/equivalence/object_label_measurements.py'
    metadata_import = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(measurements)),
        rationale='Load the existing label-domain provider for the two retired domain projections.',
        replacements=(SourceTextReplacement(
            '    ObjectLabelDomain,\n', '    ObjectLabelDomain,\n    ObjectLabelDomainMetadataStrategy,\n',
        ),),
    )
    calls = tuple(ReplaceExpressionPatternOperation(
        pattern_source=before, replacement_source=after,
        file_paths=tuple(str(path) for path in consumers),
        rationale='Decode raw optional plane identities once at ObjectInstanceKey.from_id; each nominal member then owns its plane behavior. The metadata strategy method preserves the exact declared-domain algorithm.',
    ) for before, after in (
        ('ObjectInstanceKey($ID, slice_index=$PLANE)', 'ObjectInstanceKey.from_id($ID, slice_index=$PLANE)'),
        ('ObjectInstanceKey($ID, $PLANE)', 'ObjectInstanceKey.from_id($ID, $PLANE)'),
        ('ObjectInstanceKey($ID)', 'ObjectInstanceKey.from_id($ID)'),
        ('dense_object_label_identity_domains($LABELS)', 'ObjectLabelDomainMetadataStrategy.for_value($LABELS).declared_plane_domains()'),
        ('dense_object_label_plane_id_domains($LABELS)', 'ObjectLabelDomainMetadataStrategy.for_value($LABELS).declared_plane_domains()'),
    ))
    plan = CodemodPlanSequence.compose((
        CodemodPlanDocument(recipes=(RefactorRecipe(
            recipe_id='object-instance-owners', operations=(owner_change, *imports, metadata_import),
        ),)),
        *(CodemodPlanDocument(recipes=(RefactorRecipe(
            recipe_id=f'object-instance-caller-shape-{index}', operations=(operation,),
        ),)) for index, operation in enumerate(calls)),
    ))
    result = run_codemod(plan, paths=(root / 'src', *consumers),
                         auto_context=False, apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
