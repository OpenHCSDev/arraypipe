"""Restore ROI reader membership and select image metadata at its boundary."""

import argparse
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
    run_codemod,
    snapshot_from_paths,
)
from nominal_refactor_advisor.refactors.rebase_class import RebaseClassOperation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "src/arraypipe"
    metadata = source / "source/workspace_metadata.py"
    snapshot = snapshot_from_paths(
        (
            source / "io/result_file_formats.py",
            source / "source/result_preview.py",
            source / "io/virtual_workspace_metadata_schema.py",
            metadata,
            args.consumer / "openhcs/domains/microscopy/roi/__init__.py",
        ),
        auto_context=False,
    )
    operations = [
        RebaseClassOperation(
            target=SourceRewriteTarget(
                file_path=str(source / "source/result_preview.py"),
                qualname="DatasetResultFilePreviewReader",
            ),
            old_base="arraypipe.io.result_file_formats.ResultFilePreviewReader",
            new_base="arraypipe.io.result_file_formats.RoiPreviewReader",
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(
                file_path=str(metadata),
                qualname="WorkspaceMetadataHandler._metadata_subdirectories",
            ),
            rationale=(
                "This image metadata reader must exclude explicitly empty pixel "
                "inventories before all field, aggregate and UI consumers; "
                "incomplete image records still undergo image validation."
            ),
            replacements=(
                SourceTextReplacement(
                    "        root = (\n",
                    "        subdirectories = dict(\n"
                    "            WorkspaceMetadataSubdirectories(metadata_document).image_items()\n"
                    "        )\n"
                    "        if not subdirectories:\n"
                    "            raise MetadataNotFoundError(\n"
                    "                f\"No image subdirectories found in metadata for {dataset_root}\"\n"
                    "            )\n\n"
                    "        root = (\n",
                ),
            ),
        ),
    ]
    result = run_codemod(
        operations,
        paths=(root / "src", args.consumer / "openhcs"),
        snapshot=snapshot,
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
