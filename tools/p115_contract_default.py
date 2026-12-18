"""Put the compiled contract on the existing call base, then remove its copy."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
    run_codemod,
)
from nominal_refactor_advisor.refactors.adopt_mixin import AdoptMixinOperation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()
root = Path("/home/ts/wt/pi-openhcs2--P115--arraypipe")
base = SourceRewriteTarget(
    file_path=str(root / "src/arraypipe/array_callable/processing_contracts.py"),
    qualname="ContractCall",
)
implementation = PatchTargetOperation(
    target=base,
    rationale="Both library and CellProfiler calls already carry the compiled contract; the existing call base owns its getter.",
    replacements=(
        SourceTextReplacement(
            "    func: Callable[..., Any]\n    image: Any",
            "    func: Callable[..., Any]\n    _callable_contract: CallableContract\n    image: Any",
        ),
        SourceTextReplacement(
            '    @property\n    @abstractmethod\n    def callable_contract(self) -> CallableContract:\n        """The compiled callable contract of ``func``."""',
            "    @property\n    def callable_contract(self) -> CallableContract:\n        return self._callable_contract",
        ),
    ),
)
remove_copy = AdoptMixinOperation(
    target=base,
    adopters=(SourceRewriteTarget(
        file_path=str(root / "src/arraypipe/array_callable/library_contract_call.py"),
        qualname="LibraryContractCall",
    ),),
    drop_members=("callable_contract",),
)
result = run_codemod(
    [implementation, remove_copy], paths=root / "src", apply=args.apply,
    max_seconds=180,
)
print(result, flush=True)
print(result.unified_diff(), flush=True)
if not result.is_clean:
    raise SystemExit(1)
