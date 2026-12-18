"""Put the build-time skill resource provider below runtime MCP registration."""

import argparse
from pathlib import Path
from nominal_refactor_advisor.codemod import extract_symbol_closure_operation, run_codemod

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--consumer', type=Path, required=True)
parser.add_argument('--apply', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
operation = extract_symbol_closure_operation(
    root / 'src/arraypipe/mcp/client_registration_models.py',
    root / 'src/arraypipe/agent/skill_bundle.py',
    ('AgentSkillBundle', 'unredirected_absolute_path'),
    destination_docstring='Build-time skill resources and filesystem destination checks.',
    rationale='OpenHCS packaging reads this stdlib-only provider without importing an installed runtime. MCP registration depends on the provider, not the reverse.',
)
result = run_codemod(
    operation, paths=(root / 'src', args.consumer / 'openhcs', args.consumer / 'scripts'),
    context_roots=(args.consumer,),
    exclude_paths=(args.consumer / 'external', root / 'external'),
    mutate_siblings=True, auto_context=False,
    apply=args.apply, max_seconds=180,
)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
