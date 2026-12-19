"""Runtime callable and payload type aliases for FunctionStep."""

from __future__ import annotations

from enum import Enum
from typing import Mapping, Sequence, TypeVar

from arraypipe.artifacts.payloads import NoMainFlowOutput
from arraypipe.artifacts.plans import ArtifactInputPlan, ArtifactSpecRef
from arraypipe.array_callable.function_pattern_syntax import (
    InvocationArtifactInputProjectionKey,
    RuntimeComponentValue,
)
from arraypipe.array_callable.function_patterns import InvocationArtifactInputEdgePlan
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.measurements.runtime_measurements import MeasurementTable
from arraypipe.measurements.runtime_spatial_graph import SpatialGraph
from arraypipe.object_labels.runtime_object_labels import ObjectLabelValue
from arraypipe.payload.runtime_array_values import RuntimeArrayData
from arraypipe.payload.runtime_slice_alignment import RuntimeSliceAlignedValueSet
from arraypipe.payload.runtime_plane_projection import RuntimeSliceProjectableValue
from arraypipe.payload.runtime_tabular_values import ColumnarRows

ArtifactInputPlanKeyT = TypeVar(
    "ArtifactInputPlanKeyT",
    ArtifactSpecRef,
    InvocationArtifactInputProjectionKey,
)
ArtifactInputPlanT = TypeVar(
    "ArtifactInputPlanT",
    ArtifactInputPlan,
    InvocationArtifactInputEdgePlan,
)
ArtifactInputPlans = Mapping[ArtifactInputPlanKeyT, ArtifactInputPlanT]

JsonValue = RuntimeComponentValue | Mapping[str, "JsonValue"] | Sequence["JsonValue"]

FunctionOutputContextualizedValue = (
    RuntimeArrayData
    | ObjectLabelValue
    | ColumnarRows
    | MeasurementTable
    | SpatialGraph
    | RuntimeSliceAlignedValueSet
)
RuntimePayload = FunctionOutputContextualizedValue
RuntimeFunctionOutput = RuntimePayload | NoMainFlowOutput | tuple[RuntimePayload, ...]
RuntimeCallableArgument = (
    RuntimeComponentValue
    | Enum
    | RuntimeSliceProjectableValue
    | RuntimeArrayData
    | ExecutingContext
    | Mapping[str, "RuntimeCallableArgument"]
    | Sequence["RuntimeCallableArgument"]
)
RuntimeCallableKwargs = Mapping[str, RuntimeCallableArgument]
