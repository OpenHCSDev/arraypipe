from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import _MISSING_TYPE, MISSING, dataclass, field, replace
from functools import cached_property
from typing import ClassVar

import numpy as np
from arraypipe.materialization.options import SourceOptions
from arraypipe.materialization.outputs import (
    MaterializationValue,
    _materialization_sequence,
)
from arraypipe.payload.runtime_array_values import runtime_array_operand
from arraypipe.payload.runtime_plane_projection import as_runtime_value
from arraypipe.payload.runtime_projection_source_identity import (
    OptionalSourceIdentity,
    RuntimeProjectionSourceIdentityRequest,
)
from arraypipe.payload.runtime_slice_projection import RuntimeProjectedPayloadItem
from metaclass_registry import AutoRegisterMeta



class MaterializationSourceProjection(ABC, metaclass=AutoRegisterMeta):
    """Projection strategy for writer source options."""

    __registry_key__ = "source_type"
    __skip_if_no_key__ = True
    source_type: ClassVar[type | None] = None
    __registry__: ClassVar[dict[type, type[MaterializationSourceProjection]]] = {}

    @classmethod
    def from_source(cls, source) -> MaterializationSourceProjection:
        source_type = source.__class__
        try:
            projection_type = cls.__registry__[source_type]
        except KeyError as exc:
            raise TypeError(
                "Unsupported materialization source selector type: "
                f"{source_type.__name__}"
            ) from exc
        return projection_type.build(source)

    @classmethod
    @abstractmethod
    def build(cls, source) -> MaterializationSourceProjection:
        """Build a projection from the declared source selector."""

    @abstractmethod
    def project(self, value: MaterializationValue) -> MaterializationValue:
        """Return the payload seen by materialization writers."""


def _materialization_sequence_type(value: MaterializationValue) -> type | None:
    if isinstance(value, (list, tuple)):
        return value.__class__
    return None


@dataclass(frozen=True)
class MaterializationInputItem(RuntimeProjectedPayloadItem):
    """One materialization payload item with semantic metadata preserved."""

    @classmethod
    def from_payload(
        cls,
        value: MaterializationValue,
        *,
        source_description: str = "materialization payload",
    ) -> MaterializationInputItem:
        return cls(value=value, source_description=source_description)

    @property
    def data(self) -> MaterializationValue:
        return runtime_array_operand(as_runtime_value(self.value).array_data)

    def has_leading_plane_axis(self) -> bool:
        """Whether the payload's first dimension is a declared plane axis."""
        return self.metadata.plane_axis.leading_plane_dimensions > 0

    def projected_items(self) -> tuple[MaterializationInputItem, ...]:
        """Project this payload item into its runtime-slice materialization items."""
        return tuple(
            MaterializationInputItem(
                value=item.value,
                source_description=item.source_description,
                runtime_plane_metadata=item.runtime_plane_metadata,
            )
            for item in OptionalSourceIdentity.project_payload_items(
                RuntimeProjectionSourceIdentityRequest(
                    value=self.value,
                    source_description=self.source_description,
                    plane_projection=as_runtime_value(
                        self.value
                    ).materialization_plane_projection(),
                )
            )
        )


@dataclass(frozen=True)
class SourcePlaneProjectionContract:
    """Source-plane provenance declared by the payload before slice projection."""

    plane_count_sources: tuple[int, ...] = ()

    @classmethod
    def from_payloads(
        cls,
        payloads: tuple[MaterializationValue, ...],
    ) -> SourcePlaneProjectionContract:
        return cls(
            tuple(
                plane_count_source
                for payload in payloads
                for plane_count_source in (
                    as_runtime_value(payload).image_metadata.source_provenance.plane_count_sources
                )
            )
        )

    @property
    def requires_source_identity(self) -> bool:
        return bool(self.plane_count_sources)


@dataclass(frozen=True)
class MaterializationInput:
    """Normalized writer input with data and metadata from one authority."""

    items: tuple[MaterializationInputItem, ...]
    unprojected_items: tuple[MaterializationInputItem, ...] = ()
    sequence_type: type | None = None
    source_plane_projection: SourcePlaneProjectionContract = field(
        default_factory=SourcePlaneProjectionContract
    )

    @classmethod
    def from_source(
        cls,
        value: MaterializationValue,
        options: SourceOptions,
    ) -> MaterializationInputSource:
        """Bind a writer payload and source options for projection."""
        return MaterializationInputSource(
            source_value=value,
            source_options=options,
            input_cls=cls,
        )

    is_sequence: ClassVar[bool] = False

    @property
    def data(self) -> MaterializationValue:
        data_items = [item.data for item in self.items]
        if self.sequence_type is None:
            if not data_items:
                return None
            return data_items[0]
        return self.sequence_type(data_items)

    @classmethod
    def classified(cls, items: tuple[MaterializationInputItem, ...], unprojected_items: tuple[MaterializationInputItem, ...] = (), sequence_type: type | None = None, source_plane_projection: SourcePlaneProjectionContract | _MISSING_TYPE = MISSING) -> MaterializationInput:
        if isinstance(source_plane_projection, _MISSING_TYPE):
            source_plane_projection = SourcePlaneProjectionContract()
        return (
            IsSequenceMaterializationInput(items=items, unprojected_items=unprojected_items, sequence_type=sequence_type, source_plane_projection=source_plane_projection)
            if sequence_type is not None
            else cls(items=items, unprojected_items=unprojected_items, sequence_type=sequence_type, source_plane_projection=source_plane_projection)
        )

    def slices(self) -> tuple[MaterializationValue, ...]:
        if len(self.items) != 1:
            raise ValueError('TIFF stack materialization requires exactly one payload or an explicit payload sequence.')
        item = self.items[0]
        if not item.has_leading_plane_axis():
            return (item.data,)
        data = np.asarray(item.data)
        if data.ndim < 3 or data.shape[0] <= 0:
            raise ValueError(f'TIFF stack payload storage does not match its declared leading plane axis: shape {data.shape!r}.')
        return tuple((data[index] for index in range(data.shape[0])))


@dataclass(frozen=True)
class IsSequenceMaterializationInput(MaterializationInput):
    """MaterializationInput subtype where is_sequence holds."""

    is_sequence = True

    def slices(self) -> tuple[MaterializationValue, ...]:
        return tuple((item.data for item in self.items))


@dataclass(frozen=True)
class MaterializationInputSource:
    """Writer payload and source options bound for single-pass projection."""

    source_value: MaterializationValue
    source_options: SourceOptions
    input_cls: type[MaterializationInput] = MaterializationInput

    @cached_property
    def projected_source(
        self,
    ) -> tuple[
        tuple[MaterializationValue, ...],
        tuple[MaterializationInputItem, ...],
        type | None,
    ]:
        projected = MaterializationSourceProjection.from_source(
            self.source_options.source
        ).project(self.source_value)
        source_payloads = _materialization_sequence(projected)
        unprojected_items = tuple(
            MaterializationInputItem.from_payload(source_payload)
            for source_payload in source_payloads
        )
        return (
            source_payloads,
            unprojected_items,
            _materialization_sequence_type(projected),
        )

    def unprojected(self) -> MaterializationInput:
        _, items, sequence_type = self.projected_source
        return self.input_cls.classified(
            items=items,
            unprojected_items=items,
            sequence_type=sequence_type,
        )

    def runtime_slice_projected(self) -> MaterializationInput:
        source_payloads, unprojected_items, sequence_type = self.projected_source
        return self.input_cls.classified(
            items=tuple(
                item
                for unprojected_item in unprojected_items
                for item in unprojected_item.projected_items()
            ),
            unprojected_items=unprojected_items,
            sequence_type=sequence_type,
            source_plane_projection=SourcePlaneProjectionContract.from_payloads(
                source_payloads
            ),
        )

    def image_projected(self) -> MaterializationInput:
        """Preserve intrinsic images while projecting ordinary runtime planes."""
        unprojected = self.unprojected()
        items: list[MaterializationInputItem] = []
        for image in unprojected.items:
            if image.metadata.persists_whole_image():
                items.append(image)
            else:
                items.extend(image.projected_items())
        return replace(
            unprojected,
            items=tuple(items),
            source_plane_projection=SourcePlaneProjectionContract.from_payloads(
                tuple(item.value for item in unprojected.items)
            ),
        )
