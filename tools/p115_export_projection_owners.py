"""Restore export projections without rescanning all outputs for each axis/record."""

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)


STEP_INDEXES = '''

    @cached_property
    def export_axes_by_path(self) -> Mapping[Path, frozenset[str]]:
        """Index saved scopes once; explicit exporter numbering takes precedence."""
        axes: dict[Path, set[str]] = {}
        for address, locations in self.materialized_locations_by_address.items():
            for location in locations:
                axes.setdefault(Path(location.path), set()).add(address.key.scope.axis_id)
        for path, numbers in self.sample_numbers_by_export_path.items():
            axes[path] = set(numbers)
        return MappingProxyType({path: frozenset(values) for path, values in axes.items()})

    @cached_property
    def saved_table_shapes_by_path(self) -> Mapping[Path, tuple[tuple[str, ...], int]]:
        """The writer's table-shape observations, indexed once for every projection."""
        return MappingProxyType({
            Path(location.path): shape
            for locations in self.materialized_locations_by_address.values()
            for location in locations
            if (shape := location.saved_table_shape()) is not None
        })
'''

RECORD_INDEXES = '''

    @cached_property
    def _output_paths_by_axis(self) -> Mapping[str, tuple[Path, ...]]:
        paths: dict[str, list[Path]] = {}
        axes = self.outputs.export_axes_by_path
        for path in self.output_files:
            for axis_id in axes.get(path, ()):
                paths.setdefault(axis_id, []).append(path)
        return MappingProxyType({axis: tuple(values) for axis, values in paths.items()})

    @cached_property
    def _table_positions_by_path(self) -> Mapping[Path, tuple[int, ...]]:
        positions: dict[Path, list[int]] = {}
        for index, path in enumerate(self.table_outputs):
            positions.setdefault(path, []).append(index)
        return MappingProxyType({path: tuple(values) for path, values in positions.items()})

    def for_execution_axis(self, axis_id: str) -> RuntimeExportObservation:
        """Select numbered/scoped files in their original observation order."""
        return type(self).from_output_paths(
            self._output_paths_by_axis.get(axis_id, ()), outputs=self.outputs,
        )

    def with_runtime_artifact_tables(
        self, runtime_records_by_axis: Mapping[str, tuple[StoredRuntimeValue, ...]],
    ) -> RuntimeExportObservation:
        """Keep table exports owned by the selected runtime artifact records."""
        paths = tuple(dict.fromkeys(
            path
            for records in runtime_records_by_axis.values()
            for record in records
            for table_record in record.key.artifact_type.payload_shape.table_export_records((record,))
            for path in self.matching_table_outputs(table_record)
        ))
        return type(self)(
            table_outputs=paths, image_outputs=self.image_outputs,
            table_headers_by_path={path: self.table_headers_by_path[path] for path in paths},
            table_row_counts_by_path={path: self.table_row_counts_by_path[path] for path in paths},
            output_files=self.output_files, outputs=self.outputs,
        )
'''


def class_source(path: Path, name: str) -> str:
    source = path.read_text()
    node, = (node for node in ast.parse(source).body
             if isinstance(node, ast.ClassDef) and node.name == name)
    return ast.get_source_segment(source, node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    step = root / 'src/arraypipe/context/step_execution_observation.py'
    record = root / 'src/arraypipe/materialization/runtime_export_models.py'
    shape = root / 'src/arraypipe/artifacts/payloads.py'
    table = root / 'src/arraypipe/payload/runtime_tabular_values.py'
    old_step = class_source(step, 'StepExecutionObservation')
    old_record = class_source(record, 'RuntimeExportObservation')
    old_shape = class_source(shape, 'PayloadShape')
    old_table = class_source(table, 'TablePayloadShape')
    new_record = old_record.replace(
        '''        saved_tables = {
            Path(location.path): shape
            for locations in outputs.materialized_locations_by_address.values()
            for location in locations
            if (shape := location.saved_table_shape()) is not None
        }''',
        '        saved_tables = outputs.saved_table_shapes_by_path',
    ).replace(
        '''        owned_paths = frozenset(observation_paths_for(self.outputs, record))
        return tuple(path for path in self.table_outputs if path in owned_paths)''',
        '''        positions = self._table_positions_by_path
        indexes = sorted(
            index
            for path in frozenset(observation_paths_for(self.outputs, record))
            for index in positions.get(path, ())
        )
        return tuple(self.table_outputs[index] for index in indexes)''',
    ) + RECORD_INDEXES.rstrip()
    operations = (
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(step)),
            rationale='Frozen step observation owns exporter numbering and saved writer metadata. Index each once so axis selection and table projection do not rescan every retained output per consumer.',
            replacements=(
                SourceTextReplacement('from pathlib import Path', 'from pathlib import Path\nfrom functools import cached_property'),
                SourceTextReplacement(old_step, old_step + STEP_INDEXES.rstrip()),
            ),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(record)),
            rationale='Restore both required record projections using the existing metadata owner. Derived indexes preserve file order, numbering precedence and duplicate table entries while replacing per-axis/per-record whole-collection scans. The record remains frozen; a dictionary permits cached derived properties, excluded from its dataclass/wire fields.',
            replacements=(
                SourceTextReplacement('from pathlib import Path', 'from pathlib import Path\nfrom functools import cached_property'),
                SourceTextReplacement('@dataclass(frozen=True, slots=True)\nclass RuntimeExportObservation:', '@dataclass(frozen=True)\nclass RuntimeExportObservation:'),
                SourceTextReplacement(old_record, new_record),
            ),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(shape)),
            rationale='A payload shape owns admission to table export projection; non-table shapes supply no records instead of an external type switch.',
            replacements=(SourceTextReplacement(old_shape, old_shape + '''

    @classmethod
    def table_export_records[T](cls, records: tuple[T, ...]) -> tuple[T, ...]:
        """Non-table payloads do not contribute table export records."""
        return ()'''),),
        ),
        PatchTargetOperation(
            target=SourceRewriteTarget(file_path=str(table)),
            rationale='The table payload member supplies its table records through the inherited projection contract. Current MRO has no table subclasses; this preserves the archived exact table-shape admission without a copied classifier.',
            replacements=(SourceTextReplacement(old_table, old_table + '''

    @classmethod
    def table_export_records[T](cls, records: tuple[T, ...]) -> tuple[T, ...]:
        """Every record declared with this table shape can own table exports."""
        return records'''),),
        ),
    )
    result = run_codemod(operations, paths=root / 'src', auto_context=False,
                         apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
