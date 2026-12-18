"""Assemble source and callable config sections before publishing the root type."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)


def patch(path: Path, rationale: str, *changes: tuple[str, str]) -> PatchTargetOperation:
    return PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(path)), rationale=rationale,
        replacements=tuple(SourceTextReplacement(old, new) for old, new in changes),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--objectstate-root', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    state = args.objectstate_root
    operations = (
        patch(state / 'src/objectstate/lazy_factory.py',
              'Own inherited-default preparation independently of root-field registration; the existing global decorator and dependency-lower section declarations share the same operation.',
              ('def rebuild_with_none_defaults(\n',
               'def inherited_none_defaults(cls: Type) -> Type:\n'
               '    """Prepare inherited dataclass defaults before exporting its declaration."""\n'
               '    inherited_fields = get_inherited_field_names(cls)\n'
               '    return (\n'
               '        rebuild_with_none_defaults(cls, inherited_fields)\n'
               '        if inherited_fields else cls\n'
               '    )\n\n\n'
               'def rebuild_with_none_defaults(\n'),
              ('                inherited_fields = get_inherited_field_names(actual_cls)\n'
               '                if inherited_fields:\n'
               '                    actual_cls = rebuild_with_none_defaults(actual_cls, inherited_fields)',
               '                actual_cls = inherited_none_defaults(actual_cls)')),
        patch(root / 'src/arraypipe/config/config_sections.py',
              'Section families own assembly membership. Domain, dataset-source and callable sections register in separate root phases, keeping constructor order independent of import order.',
              ('class GlobalConfigSection:', 'class ConfigSection:'),
              ('tuple[type[GlobalConfigSection]', 'tuple[type[ConfigSection]'),
              ('list[type[GlobalConfigSection]', 'list[type[ConfigSection]'),
              ('set[type[GlobalConfigSection]', 'set[type[ConfigSection]'),
              ('__all__ = ["GlobalConfigSection"]',
               'class GlobalConfigSection(ConfigSection):\n'
               '    """A domain section registered before kernel sections."""\n\n\n'
               'class SourceConfigSection(ConfigSection):\n'
               '    """Dataset-source sections registered after core defaults."""\n\n\n'
               'class CallableConfigSection(ConfigSection):\n'
               '    """Callable defaults registered after dataset-source sections."""')),
        patch(root / 'src/arraypipe/dataset_sources/source_bindings_config.py',
              'Source declarations do not import or mutate the root they extend. Prepare step inheritance at declaration time, retaining the same defaults and metadata before EMPTY_SOURCE_BINDINGS is constructed.',
              ('from typing import TYPE_CHECKING, Self', 'from typing import ClassVar, Self'),
              ('from objectstate import get_base_type_for_lazy',
               'from objectstate import get_base_type_for_lazy\n'
               'from objectstate.lazy_factory import inherited_none_defaults\n'
               'from arraypipe.config.config_sections import SourceConfigSection'),
              ('from arraypipe.config.pipeline_config import (\n'
               '    Enableable,\n'
               '    global_pipeline_config,\n'
               '    register_config_section_module,\n'
               ')', 'from python_introspect import Enableable'),
              ('@global_pipeline_config(\n'
               '    inherit_as_none=False,\n'
               '    preview_label="SRC",\n'
               '    abbreviation="src",\n'
               ')\n', ''),
              ('class SourceBindingsConfig(SourceBindingDeclarationsMixin, _SourceBindingPlanBase):',
               'class SourceBindingsConfig(SourceBindingDeclarationsMixin, _SourceBindingPlanBase, SourceConfigSection):'),
              ('    source_filters: tuple[SourceFilterClause, ...] = ()',
               '    global_config_options: ClassVar[Mapping[str, object]] = {\n'
               '        "inherit_as_none": False, "preview_label": "SRC", "abbreviation": "src",\n'
               '    }\n\n'
               '    source_filters: tuple[SourceFilterClause, ...] = ()'),
              ('@global_pipeline_config(\n'
               '    preview_label="STEP_SRC",\n'
               '    abbreviation="step_src",\n'
               ')\n', '@inherited_none_defaults\n'),
              ('    enabled: bool = False',
               '    global_config_options: ClassVar[Mapping[str, object]] = {\n'
               '        "inherit_as_none": False, "preview_label": "STEP_SRC", "abbreviation": "step_src",\n'
               '    }\n\n'
               '    enabled: bool = False'),
              ('register_config_section_module(__name__)\n\n'
               'if TYPE_CHECKING:\n'
               '    class LazySourceBindingsConfig(SourceBindingsConfig):\n'
               '        pass\n\n'
               '    class LazyStepSourceBindingsConfig(StepSourceBindingsConfig):\n'
               '        pass\n', '')),
        patch(root / 'src/arraypipe/config/dtype_config.py',
              'Declare callable-section membership at the dtype owner, not in import timing.',
              ('from arraypipe.config.config_sections import GlobalConfigSection',
               'from arraypipe.config.config_sections import CallableConfigSection'),
              ('    GlobalConfigSection,', '    CallableConfigSection,')),
        patch(root / 'src/arraypipe/config/pipeline_config.py',
              'Load both lower declaration families before one final field injection. Delete the late mutation API and its module roster; namespace ownership follows declared sections.',
              ('from typing import TYPE_CHECKING, Any, Optional, List, Annotated, ClassVar, TypeVar',
               'from typing import Any, Optional, List, Annotated, ClassVar, TypeVar'),
              ('from arraypipe.config.config_sections import GlobalConfigSection',
               'from arraypipe.config.config_sections import (\n'
               '    CallableConfigSection, ConfigSection, GlobalConfigSection, SourceConfigSection,\n'
               ')'),
              ('def _register_declared_global_sections() -> None:\n'
               '    """Register every declared GlobalConfigSection once in base-before-subclass order."""',
               'def _register_declared_global_sections(\n'
               '    section_family: type[ConfigSection] = GlobalConfigSection,\n'
               ') -> None:\n'
               '    """Register the declared assembly phase in base-before-subclass order."""'),
              ('    for section in GlobalConfigSection.declared_sections():',
               '    for section in section_family.declared_sections():'),
              ('from objectstate.lazy_factory import _inject_all_pending_fields\n'
               'import arraypipe.config.dtype_config\n\n'
               '_register_declared_global_sections()\n'
               '_inject_all_pending_fields()',
               'from objectstate.lazy_factory import _inject_all_pending_fields\n'
               'import arraypipe.dataset_sources.source_bindings_config\n\n'
               '_register_declared_global_sections(SourceConfigSection)\n\n'
               'import arraypipe.config.dtype_config\n\n'
               '_register_declared_global_sections(CallableConfigSection)\n'
               '_inject_all_pending_fields()'),
              ('_extra_config_section_modules: list[str] = []\n\n\n'
               'def register_config_section_module(module_name: str) -> None:\n'
               '    """Register a late-imported config section module and inject its global fields."""\n'
               '    if module_name not in _extra_config_section_modules:\n'
               '        _extra_config_section_modules.append(module_name)\n'
               '    _inject_all_pending_fields()\n'
               '    require_stated_field_types(GlobalPipelineConfig)\n\n\n', ''),
              ('    for module_name in (\n'
               '        "arraypipe.config.streaming_config_base",\n'
               '        *_active_domain_config_modules(),\n'
               '        *_extra_config_section_modules,\n'
               '    ):\n'
               '        module = _sys.modules.get(module_name)\n'
               '        if module is not None:\n'
               '            namespace.update(vars(module))',
               '    for module_name in dict.fromkeys((\n'
               '        *(section.__module__ for section in ConfigSection.declared_sections()),\n'
               '        *_active_domain_config_modules(),\n'
               '    )):\n'
               '        namespace.update(vars(_sys.modules[module_name]))'),
              ('if TYPE_CHECKING:\n    global_pipeline_config: Any\n', '')),
    )
    result = run_codemod(operations, paths=(root / 'src', state / 'src'),
                         auto_context=False, apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
