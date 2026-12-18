"""Exercise actual retained grid and columnar payload providers."""

import inspect
import json
import numpy as np

from arraypipe.util.field_spec import FieldSpec
from arraypipe.payload.runtime_tabular_values import FilteredColumnarRows
from arraypipe.measurements.runtime_spatial_grid import (
    SpatialGrid, SpatialGridSpacingFields, SpatialGridOrdering,
    SpatialGridOrigin, _SpatialGridWirePayload,
)

rows = FilteredColumnarRows(
    _fields=(FieldSpec('Area', float),),
    _columns={'Area': np.array([1.25, 2.5])},
)
print('ROWS', json.dumps(rows.to_jsonable()), flush=True)
if rows.to_jsonable() != [{'Area': 1.25}, {'Area': 2.5}]:
    raise RuntimeError('Columnar payload changed values or row identity')
wire = _SpatialGridWirePayload.from_mapping({
    'rows': 2, 'columns': 3, 'x_spacing': 4.0, 'y_spacing': 6.0,
    'x_origin': 1.0, 'y_origin': 2.0, 'slice_index': 0,
    'source_provenance': {},
})
print('WIRE', wire, flush=True)
if wire.ordering is not SpatialGridOrdering.BY_ROWS:
    raise RuntimeError('Grid spacing lost its declared default ordering')
if (wire.rows, wire.columns, wire.x_spacing, wire.y_spacing) != (2, 3, 4.0, 6.0):
    raise RuntimeError('Grid wire fields changed')
print('PUBLIC_GRID_CONSTRUCTOR', inspect.signature(SpatialGrid), flush=True)
print('PROVIDER_SOURCES', inspect.getfile(type(rows)), inspect.getfile(SpatialGridSpacingFields), flush=True)
