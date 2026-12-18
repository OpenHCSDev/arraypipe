"""Declare dtype defaults before the global config's field-injection phase."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget,
    SourceTextReplacement, extract_symbol_closure_operation, run_codemod,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'src/arraypipe/array_steps/function_step.py'
    destination = root / 'src/arraypipe/config/dtype_config.py'
    declare = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(source)),
        rationale='Dtype defaults are a GlobalConfigSection declaration, not a late mutation caused by importing FunctionStep. Section modules must not import the root config they extend.',
        replacements=(
            SourceTextReplacement('from typing import TYPE_CHECKING, Annotated', 'from typing import Annotated'),
            SourceTextReplacement(
                'from arraypipe.config.pipeline_config import (\n    AnnotatedDataclassValidationMixin,\n    global_pipeline_config,\n    register_config_section_module,\n)',
                'from python_introspect import AnnotatedDataclassValidationMixin\nfrom arraypipe.config.config_sections import GlobalConfigSection',
            ),
            SourceTextReplacement('@global_pipeline_config\n@dataclass(frozen=True)\nclass DtypeConfig(', '@dataclass(frozen=True)\nclass DtypeConfig('),
            SourceTextReplacement('    DtypeConversionConfig,\n):', '    DtypeConversionConfig,\n    GlobalConfigSection,\n):'),
            SourceTextReplacement(
                'register_config_section_module(__name__)\n\nif TYPE_CHECKING:\n    class LazyDtypeConfig(DtypeConfig):\n        pass\n',
                '',
            ),
        ),
    )
    relocate = extract_symbol_closure_operation(
        source, destination, ('DtypeConfig',),
        destination_docstring='Dtype configuration declared before global root fields are assembled.',
        rationale='Keep this source declaration below its FunctionStep and global-config consumers, with registration anchored before root field injection.',
    )
    register = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(root / 'src/arraypipe/config/pipeline_config.py')),
        rationale='Load the dependency-lower dtype section before final root injection. Compare the resulting constructor order with the retained complete schema. The native registration-anchor preview omitted this plain-subclass registration; retain that failed coverage separately.',
        replacements=(SourceTextReplacement(
            'from objectstate.lazy_factory import _inject_all_pending_fields\n\n_inject_all_pending_fields()',
            'from objectstate.lazy_factory import _inject_all_pending_fields\nimport arraypipe.config.dtype_config\n\n_register_declared_global_sections()\n_inject_all_pending_fields()',
        ),),
    )
    result = run_codemod((declare, relocate, register), paths=root / 'src',
                         auto_context=False, apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
