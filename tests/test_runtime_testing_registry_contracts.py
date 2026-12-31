from __future__ import annotations

import numpy as np

from arraypipe.array_callable.processing_contracts import (
    ContractProbe,
    FlexibleContract,
    ProcessingContract,
    Pure2DContract,
    Pure3DContract,
    VolumetricToSliceContract,
)
from arraypipe.array_callable.runtime_testing_registry import RuntimeTestingRegistryBase
from arraypipe.payload.runtime_array_values import is_array_payload


class _DegeneratePyclesperantoArray:
    """Simulates pyclesperanto.pointlist_to_labelled_spots device output."""

    __module__ = "pyclesperanto._tier0"

    @property
    def shape(self) -> tuple[int, ...]:
        raise ValueError("Invalid dimension value")


class _ValidPyclesperantoArray:
    __module__ = "pyclesperanto._tier0"

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class _PyclesperantoContractRegistry(RuntimeTestingRegistryBase):
    MODULES_TO_SCAN = []
    MEMORY_TYPE = "pyclesperanto"
    FLOAT_DTYPE = np.float32
    module_patterns = ("pyclesperanto",)

    @classmethod
    def probe_spatial_rank(cls) -> int:
        return 2

    @property
    def library_version(self) -> str:
        return "0.24.0"

    def is_library_available(self) -> bool:
        return True

    @property
    def library_object(self) -> object:
        return None


def test_is_array_payload_rejects_degenerate_device_array_and_dtype_descriptor() -> None:
    assert is_array_payload(_DegeneratePyclesperantoArray()) is False
    assert is_array_payload(np.dtype(np.float32)) is False
    assert is_array_payload(_ValidPyclesperantoArray((3, 8, 8))) is True


def test_runtime_testing_registry_rejects_degenerate_device_outputs_and_scalar_or_1d_reductions() -> None:
    registry = object.__new__(_PyclesperantoContractRegistry)

    def pointlist_to_labelled_spots(src):
        del src
        return _DegeneratePyclesperantoArray()

    def threshold_otsu(image):
        return np.float32(np.mean(image))

    def histogram_1d(image):
        del image
        return np.zeros((256,), dtype=np.float32)

    def gaussian_flexible(image):
        return _ValidPyclesperantoArray(tuple(image.shape))

    def max_z_projection(image):
        return _ValidPyclesperantoArray(tuple(image.shape[-2:]))

    def plane_only(image):
        if image.ndim != 2:
            raise ValueError("2D only")
        return _ValidPyclesperantoArray(tuple(image.shape))

    def volume_only(image):
        if image.ndim != 3:
            raise ValueError("3D only")
        return _ValidPyclesperantoArray(tuple(image.shape))

    assert registry.classify_function_behavior(pointlist_to_labelled_spots) == (None, False)
    assert registry.classify_function_behavior(threshold_otsu) == (None, False)
    assert registry.classify_function_behavior(histogram_1d) == (None, False)
    assert registry.classify_function_behavior(gaussian_flexible) == (FlexibleContract, True)
    assert registry.classify_function_behavior(max_z_projection) == (VolumetricToSliceContract, True)
    assert registry.classify_function_behavior(plane_only) == (Pure2DContract, True)
    assert registry.classify_function_behavior(volume_only) == (Pure3DContract, True)


def test_flexible_contract_does_not_claim_sub_spatial_rank_probes() -> None:
    assert ProcessingContract.for_probe(
        ContractProbe(works_on_stack=True, works_on_plane=True, stack_result_rank=0, spatial_rank=2)
    ) is None
    assert ProcessingContract.for_probe(
        ContractProbe(works_on_stack=True, works_on_plane=True, stack_result_rank=1, spatial_rank=2)
    ) is None
