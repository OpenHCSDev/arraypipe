"""Extract the identity fields shared by core materialization and domain targets."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import SourceRewriteTarget, run_codemod
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    provider = Path(__file__).resolve().parents[1]
    operation = ExtractMixinOperation.from_sources(
        sources=(SourceRewriteTarget(
            file_path=str(provider / "src/arraypipe/materialization/contracts.py"),
            qualname="MaterializationContext",
        ),),
        member_names=(
            "artifact_source_identity",
            "artifact_filename_identity",
            "pipeline_position",
            "output_plan",
        ),
        mixin_name="MaterializationTargetIdentityFields",
        docstring="Source and filename identities, pipeline position and output plan.",
    )
    result = run_codemod(
        operation,
        paths=(provider / "src", args.consumer / "openhcs"),
        auto_context=False,
        apply=args.apply,
        max_seconds=180,
    )
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
