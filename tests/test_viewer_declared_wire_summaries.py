"""Regression invariants for omitted wire fields and unified JsonValue on viewer DeclaredRecords."""

from __future__ import annotations

import pytest
from python_introspect.nominal import DeclaredRecord, FieldCodec, MalformedRecord

from arraypipe.agent.dto.viewer_sample_roi_dto import (
    ViewerWindowRoiExample,
    ViewerWindowRoiNumericStatistics,
    ViewerWindowRoiPayloadSummary,
)
from arraypipe.runtime.viewer.viewer_array_summary import (
    ViewerArrayStatistics,
    ViewerArrayValueSummary,
    ViewerShapeCoordinateBounds,
)
from arraypipe.runtime.viewer.viewer_payload_summary import (
    ViewerPayloadContent,
    ViewerPayloadRecord,
    ViewerPayloadSummary,
)
from arraypipe.runtime.viewer.viewer_protocol import VIEWER_FIELD_ABSENT


def test_viewer_payload_and_array_summaries_preserve_omitted_vs_null_on_wire() -> None:
    sparse = ViewerPayloadSummary(
        shape=[2, 16, 16],  # type: ignore[arg-type]
        dtype="uint16",
        components={"well": "A01", "site": 1},
    )
    assert sparse.shape == (2, 16, 16)
    assert sparse.item_count is VIEWER_FIELD_ABSENT
    encoded = FieldCodec.encode_record(sparse)
    assert encoded == {
        "shape": [2, 16, 16],
        "dtype": "uint16",
        "components": {"well": "A01", "site": 1},
    }
    decoded = ViewerPayloadSummary.decode_wire(encoded)
    assert decoded.shape == (2, 16, 16)
    assert decoded.dtype == "uint16"
    assert decoded.components == {"well": "A01", "site": 1}
    assert decoded.item_count is VIEWER_FIELD_ABSENT

    with pytest.raises(MalformedRecord):
        ViewerPayloadSummary.decode_wire({"shape": None})

    stats = ViewerArrayStatistics(min=0.0, max=255.0, nonzero_count=12)
    assert FieldCodec.encode_record(stats) == {"min": 0.0, "max": 255.0, "nonzero_count": 12}

    arr_summary = ViewerArrayValueSummary(
        requested=True,
        included=False,
        omitted_reason="max_array_elements_exceeded",
    )
    assert FieldCodec.encode_record(arr_summary) == {
        "requested": True,
        "included": False,
        "omitted_reason": "max_array_elements_exceeded",
    }

    record = ViewerPayloadRecord(
        route_key="well_A01",
        path="/tmp/A01.tif",
        components={"well": "A01"},
        data_type="image",
        summary=sparse,
        array_values=(1, 2, {"nested": True}),
        array_value_summary=arr_summary,
    )
    wire_rec = FieldCodec.encode_record(record)
    roundtrip = ViewerPayloadRecord.decode_wire(wire_rec)
    assert roundtrip.summary.shape == (2, 16, 16)
    assert roundtrip.components == {"well": "A01"}
    assert roundtrip.array_values == (1, 2, {"nested": True})
    assert roundtrip.summary.item_count is VIEWER_FIELD_ABSENT


def test_viewer_roi_records_compile_unified_json_value_schemas() -> None:
    roi = ViewerWindowRoiExample(
        label=3,
        area=18.0,
        perimeter=14.0,
        source_spatial_shape_yx=[64, 64],
        type="polygon",
        centroid_yx=[12.0, 24.0],
        bbox_yxyx=[8, 20, 16, 28],
    )
    encoded_roi = FieldCodec.encode_record(roi)
    assert ViewerWindowRoiExample.decode_wire(encoded_roi).label == 3

    roi_summary = ViewerWindowRoiPayloadSummary(
        layer_route_key="roi_layer",
        payload_route_key="roi_payload",
        layer_title="ROI Layer",
        path="/tmp/rois.json",
        components={"well": "A01"},
        axis_indices=(0,),
        roi_count=1,
        returned_roi_count=1,
        roi_count_exact=True,
        roi_member_count=1,
        returned_roi_member_count=1,
        roi_duplicate_member_count=0,
        roi_payloads_truncated=False,
        area=ViewerWindowRoiNumericStatistics(min=18.0, max=18.0, mean=18.0, median=18.0),
        perimeter=None,
        bounds_yx=ViewerShapeCoordinateBounds(min_yx=(8.0, 20.0), max_yx=(16.0, 28.0), coordinate_count=4),
        coordinate_count=4,
        spatial_origin_yx=(0, 0),
        source_spatial_shape_yx=(64, 64),
        out_of_source_bounds_count=0,
        example_rois=(roi,),
    )
    assert issubclass(ViewerWindowRoiPayloadSummary, DeclaredRecord)
    decoded_summary = ViewerWindowRoiPayloadSummary.decode_wire(
        FieldCodec.encode_record(roi_summary)
    )
    assert decoded_summary.roi_count == 1
    assert decoded_summary.example_rois[0].label == 3
