"""Place the declared-folder implementation in its discovered family package."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import relocate_module_operation, run_codemod

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
operation = relocate_module_operation(
    root / 'src/arraypipe/source/source_bindings_source.py',
    root / 'src/arraypipe/dataset_sources/source_bindings_source.py',
    rationale='domain_registry_config discovers arraypipe.dataset_sources. This is the declared-file source implementation, not a forwarding module; its family membership must be discovered without a manual registration roster.',
)
result = run_codemod(operation, paths=(root / 'src', root / 'tools'),
                     exclude_paths=(Path(__file__).resolve(),),
                     auto_context=False, apply=args.apply, max_seconds=180)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
