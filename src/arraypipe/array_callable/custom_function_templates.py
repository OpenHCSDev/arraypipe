"""Starter code templates for custom functions across ArrayBridge backends."""

from __future__ import annotations

from arraybridge import MemoryType


# Public projection of ArrayBridge's framework declarations.
AVAILABLE_MEMORY_TYPES = tuple(memory_type.value for memory_type in MemoryType)

# Available template categories
AVAILABLE_TEMPLATE_CATEGORIES = ["processing", "analysis"]


def get_default_template() -> str:
    """Get the default custom function template (numpy backend)."""
    return NUMPY_TEMPLATE


NUMPY_TEMPLATE = """from arraypipe.memory import numpy
import numpy as np

# =============================================================================
# MEMORY DECORATORS - Choose ONE based on your compute backend:
#
#   @numpy         - CPU processing (default, always available)
#   @cupy          - NVIDIA GPU via CuPy (requires CUDA)
#   @torch         - PyTorch tensors (CPU or GPU)
#   @tensorflow    - TensorFlow tensors
#   @jax           - JAX arrays (CPU/GPU/TPU)
#   @pyclesperanto - GPU via OpenCL (AMD/NVIDIA/Intel)
#
# Import: from arraypipe.memory import numpy, cupy, torch, ...
# =============================================================================

@numpy
def my_custom_function(image, scale: float = 1.0, offset: float = 0.0):
    \"\"\"
    Custom array processing function.

    Args:
        image: Input array as 3D stack (C, Y, X)
        scale: Scaling factor to multiply values
        offset: Offset to add after scaling

    Returns:
        Processed array (C, Y, X)
    \"\"\"
    processed = image * scale + offset
    return processed


# =============================================================================
# ANALYSIS OUTPUTS - To produce structured data (CSVs, measurements, etc.):
#
# 1. Import the typed artifact declaration and row container:
#
#    from dataclasses import dataclass
#    from arraypipe.array_artifacts.payload_kinds import MeasurementsArtifactType
#    from arraypipe.array_artifacts.payload_relations import ArtifactMeasurementSubjectRelation
#    from arraypipe.artifacts.specs import ArtifactSpec
#    from arraypipe.measurements.measurement_row_materialization import DataclassMeasurementColumnarRows
#    from arraypipe.callable.function_contracts import artifact_outputs
#    from arraypipe.materialization import csv_only
#
# 2. Declare the semantic output and derive its columns from the row dataclass:
#
#    @dataclass(frozen=True)
#    class IntensityMeasurement:
#        slice_index: int
#        mean: float
#        std: float
#
#    @numpy
#    @artifact_outputs(
#        ArtifactSpec(
#            "measurements",
#            MeasurementsArtifactType,
#            materialization=csv_only(),
#            relations=(ArtifactMeasurementSubjectRelation(),),
#        )
#    )
#    def analyze_intensity(image, threshold: float = 0.5):
#        results = []
#        for i, slice_data in enumerate(image):
#            results.append(IntensityMeasurement(
#                slice_index=i,
#                mean=float(np.mean(slice_data)),
#                std=float(np.std(slice_data)),
#            ))
#        return image, DataclassMeasurementColumnarRows(
#            results,
#            row_type=IntensityMeasurement,
#        )
#
# =============================================================================
"""


