"""Compare candidate measurement records against the immutable pre-removal algorithms.

This is an explicit source-isolated record probe. Full benchmark discovery is a
separate consumer run after the remaining feature-key imports are migrated.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import pickle
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import openhcs
from arraypipe.equivalence.policy import RuntimeEquivalencePolicy
from arraypipe.object_labels.object_instances import ObjectInstanceKey, ObjectInstanceRelationship


def module_from_source(name: str, path: Path, source: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'No source loader for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, str(path), 'exec'), vars(module))
    return module


def archived_module(root: Path, relative: str, name: str) -> ModuleType:
    source = subprocess.check_output(
        ['git', '-C', str(root), 'show', f'948c2a0:{relative}'], text=True,
    )
    return module_from_source(name, root / relative, source)


def candidate_module(root: Path, relative: str, name: str) -> ModuleType:
    path = root / relative
    return module_from_source(name, path, path.read_text())


def same_number(before: float | None, after: float | None) -> None:
    if before is None:
        assert after is None, (before, after)
        return
    assert after is not None and before == after, (before, after)
    if before == 0:
        assert math.copysign(1, before) == math.copysign(1, after), (before, after)


def keys_payload(keys: tuple[ObjectInstanceKey, ...]) -> tuple[tuple[int, int | None], ...]:
    return tuple((key.object_id, key.slice_index) for key in keys)


def relationship_payload(value: ObjectInstanceRelationship) -> tuple:
    return (
        keys_payload(value.source_keys), keys_payload(value.target_keys),
        keys_payload(value.source_domain(4)), keys_payload(value.target_domain(5)),
        tuple((keys_payload((key,)), keys_payload(children))
              for key, children in value.child_keys_by_parent(source_object_count=4).items()),
        tuple((keys_payload((child,)), keys_payload((parent,)))
              for child, parent in value.parent_key_by_child().items()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.candidate_root
    args.output.mkdir(parents=True, exist_ok=True)
    archived_module(root, 'src/arraypipe/equivalence/arrays.py', 'arraypipe.equivalence.arrays')
    before = archived_module(root, 'src/arraypipe/equivalence/cells.py', '_p115_archived_cells')
    after = candidate_module(root, 'src/arraypipe/equivalence/cells.py', '_p115_candidate_cells')
    np.savez(args.output / 'numeric-records.npz',
             single=np.array([1.2345678, -0.0, np.nan, np.inf], dtype=np.float32),
             double=np.array([1.234567890123, -0.0, np.nan, -np.inf], dtype=np.float64),
             image=np.arange(12, dtype=np.uint16).reshape(3, 4))
    values: list[object] = [None, '', ' ', 'NaN', '+nan', 'infinity', '-inf', '-0.0',
                            '1.234567890123', 'nuclei', True, 0, (1, 'x'), {'value': 3}]
    with np.load(args.output / 'numeric-records.npz') as data:
        values.extend(data['single'])
        values.extend(data['double'])
        values.append(data['image'])
        count = 0
        for precision in (2, 8, 12):
            policy = RuntimeEquivalencePolicy(numeric_decimal_places=precision)
            for value in values:
                old = before.runtime_measurement_cell_signature(value, policy)
                new = after.runtime_measurement_cell_signature(value, policy)
                assert old.to_cache_payload() == new.to_cache_payload(), (value, old, new)
                assert old.sort_key == new.sort_key
                assert before.RuntimeCellMissingStrategy.for_kind(old.kind).is_missing(old) == new.is_missing()
                same_number(before.cell_signature_numeric_value(old), new.numeric_value())
                same_number(before.measurement_numeric_runtime_value(value, policy),
                            after.measurement_numeric_runtime_value(value, policy))
                assert after.RuntimeCellSignature.from_cache_payload(new.to_cache_payload()) == new
                assert pickle.loads(pickle.dumps(new)) == new
                count += 1
    for token in ('malformed', 'nan', 'inf', '-inf', '-0.0', '3.125'):
        signature = after.NumberCellSignature(token)
        try:
            result = signature.strict_finite_numeric_value()
        except ValueError:
            assert token == 'malformed'
            assert signature.finite_numeric_value() is None
        else:
            expected = float(token)
            same_number(expected if math.isfinite(expected) else None, result)
            same_number(result, signature.finite_numeric_value())
    old_objects = archived_module(root, 'src/arraypipe/object_labels/object_instance_relationships.py',
                                  '_p115_archived_instances')
    new_objects = candidate_module(root, 'src/arraypipe/object_labels/object_instances.py',
                                   '_p115_candidate_instances')
    path = args.output / 'object-records.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('slice_index', 'object_id'))
        writer.writeheader()
        writer.writerows(({'slice_index': '', 'object_id': 1},
                          {'slice_index': 0, 'object_id': 1},
                          {'slice_index': 1, 'object_id': 1}))
    with path.open(newline='') as stream:
        keys = []
        for row in csv.DictReader(stream):
            old = old_objects.ObjectInstanceKey.from_measurement_row(row, int(row['object_id']))
            new = new_objects.ObjectInstanceKey.from_measurement_row(row, int(row['object_id']))
            assert keys_payload((old,)) == keys_payload((new,))
            assert old.sort_key == new.sort_key
            assert pickle.loads(pickle.dumps(new)) == new
            keys.append(new)
        assert len(set(keys)) == 3
    for planes, plane_count in (((), None), ((0, 1, 0, 1, 1), 2)):
        old = old_objects.ObjectInstanceRelationship.from_id_columns(
            (1, 1, 0, 2, 3), (2, 3, 5, -1, 4), slice_indices=planes, slice_count=plane_count)
        new = new_objects.ObjectInstanceRelationship.from_id_columns(
            (1, 1, 0, 2, 3), (2, 3, 5, -1, 4), slice_indices=planes, slice_count=plane_count)
        assert relationship_payload(old) == relationship_payload(new)
        assert relationship_payload(old.reverse_endpoints()) == relationship_payload(new.reverse_endpoints())
    domains = (('cells', ((1, 7), (1, 9))), ('nuclei', ((1, 3),)), ('cells', ((2,), ())))
    old = old_objects.ObjectLabelInstanceDomains.from_named_plane_domains(domains)
    new = new_objects.ObjectLabelInstanceDomains.from_named_plane_domains(domains)
    assert {name: keys_payload(keys) for name, keys in old.domains_by_name.items()} == {
        name: keys_payload(keys) for name, keys in new.domains_by_name.items()}
    print('source-isolated candidate:', root, flush=True)
    print('application bootstrap:', openhcs.__file__, flush=True)
    print(f'PASS {count} actual CSV/NumPy scalar and array projections; malformed/NaN/infinity/signed-zero/cache/pickle; '
          'three plane-distinct CSV identities; payload/plane relationship domains, mappings, reversal and named domains', flush=True)


if __name__ == '__main__':
    main()
