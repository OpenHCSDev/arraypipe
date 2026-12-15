"""Default output dtype conversion configuration for array-processing callables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from arraybridge.decorators import DtypeConversion, DtypeConversionConfig
from arraypipe.config.pipeline_config import (
    AnnotatedDataclassValidationMixin,
    global_pipeline_config,
    register_config_section_module,
)
from arraypipe.payload.runtime_plane_projection import RuntimeSliceInvariantValue
from objectstate import abbreviation


@abbreviation("dtype")
@global_pipeline_config
@dataclass(frozen=True)
class DtypeConfig(
    AnnotatedDataclassValidationMixin,
    RuntimeSliceInvariantValue,
    DtypeConversionConfig,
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


register_config_section_module(__name__)

if TYPE_CHECKING:
    class LazyDtypeConfig(DtypeConfig):
        pass
