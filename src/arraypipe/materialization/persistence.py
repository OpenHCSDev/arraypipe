"""Shared persistence and export-observation policies for materialized artifacts."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from arraypipe.materialization.contracts import MaterializationSpec





class TerminalMaterializationSpec(MaterializationSpec):
    """Retain internal artifacts without declaring an external pipeline export."""

    def filename_qualifier(self, output_plan: ArtifactOutputPlan) -> str | None:
        """Retain the compiled image role without changing its source address."""
        return output_plan.retained_filename_qualifier()

    def for_participates_in_runtime_export_observation_from_output_specs(self, spec):
        return ()

    def for_participates_in_runtime_export_observation_observation(self, outputs):
        return ()

    def for_participates_in_runtime_export_observation_post_init(self, spec) -> None:
        raise TypeError(f'RuntimeExportExpectation.output_specs must contain pipeline-declared exports; {spec.name!r} is terminal persistence.')

    def for_participates_in_runtime_export_observation_reused_observation(self, outputs):
        return ()

    def participates_in_runtime_export_observation(self) -> bool:
        return False

    def observed_runtime_export_contents(
        self,
        contents: Iterable[tuple[Path, str]],
    ) -> tuple[tuple[Path, Path, str], ...]:
        del contents
        return ()

