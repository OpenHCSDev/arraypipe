"""Dtype configuration declared before global root fields are assembled."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from arraybridge.decorators import DtypeConversion, DtypeConversionConfig
from arraypipe.config.config_sections import CallableConfigSection
from arraypipe.payload.runtime_plane_projection import RuntimeSliceInvariantValue
from objectstate import abbreviation
from python_introspect import AnnotatedDataclassValidationMixin


@abbreviation("dtype")
@dataclass(frozen=True)
class DtypeConfig(
    AnnotatedDataclassValidationMixin,
    RuntimeSliceInvariantValue,
    DtypeConversionConfig,
    CallableConfigSection,
):
    """Default output dtype policy for memory-type-decorated processing functions."""

    default_dtype_conversion: Annotated[DtypeConversion, abbreviation("conv")] = (
        DtypeConversion.NATIVE_OUTPUT
    )
    """Fallback dtype conversion for decorated callables without an override.

    ``NATIVE_OUTPUT`` keeps the callable's natural output dtype and values.
    ``PRESERVE_INPUT`` rescales and casts the result to the input dtype. A
    callable- or step-level declaration can override this pipeline default.
    """

    @classmethod
    def default_value(cls) -> DtypeConfig:
        """Return the inheritable OpenHCS callable default."""
        return cls()

    @classmethod
    def annotation_type(cls) -> type[DtypeConfig]:
        """Expose the inheritable config type on callable signatures."""
        return cls
