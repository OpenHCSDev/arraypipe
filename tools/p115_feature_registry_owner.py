"""Use the target SDK's existing typed mode registry for feature projection members."""

from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    target = root / 'src/arraypipe/equivalence/feature_projection.py'
    operation = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target)),
        rationale='The target SDK already supplies KeyedAutoRegistry, not the host-only DeclaredFamily. Each projection member declares its admission to the existing typed configuration mode; the registry derives dispatch without a copied roster, name parser or new dependency.',
        replacements=(
            SourceTextReplacement('from metaclass_registry.declared_family import DeclaredFamily',
                                  'from typing import ClassVar\n\nfrom arraypipe.registry import KeyedAutoRegistry'),
            SourceTextReplacement('from arraypipe.equivalence.policy import RuntimeEquivalencePolicy',
                                  'from arraypipe.equivalence.policy import RuntimeEquivalencePolicy, RuntimeMeasurementFeatureNameMode'),
            SourceTextReplacement("    DeclaredFamily,\n    ABC,\n    affix='MeasurementNameProjection',\n    declared_name=None,",
                                  "    KeyedAutoRegistry,\n    ABC,\n    registry_key='mode',"),
            SourceTextReplacement('    known_source_names: tuple[str, ...] = ()',
                                  '    mode: ClassVar[RuntimeMeasurementFeatureNameMode]\n    known_source_names: tuple[str, ...] = ()'),
            SourceTextReplacement('member = cls.named(policy.measurement_feature_name_mode.value)',
                                  'member = cls.named(policy.measurement_feature_name_mode)'),
            SourceTextReplacement('    """Keep the complete normalized feature spelling and explicit source."""',
                                  '    """Keep the complete normalized feature spelling and explicit source."""\n\n    mode = RuntimeMeasurementFeatureNameMode.FULL'),
            SourceTextReplacement('    """Project dialect aliases, source qualifiers and directed source pairs."""',
                                  '    """Project dialect aliases, source qualifiers and directed source pairs."""\n\n    mode = RuntimeMeasurementFeatureNameMode.SEMANTIC_CORE'),
        ),
    )
    result = run_codemod((operation,), paths=root / 'src', auto_context=False, apply=True, max_seconds=120)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
