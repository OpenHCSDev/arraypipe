"""Abstract plane provenance and metadata for tensor stack composition.

Declares the provenance and metadata interfaces that the runtime plane
axis hierarchy requires for composing, selecting and validating tensor
planes.  Domain specializations implement these protocols; arraypipe
consumers use only these interfaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Self


class PlaneMetadata(ABC):
    """Metadata a tensor value carries about its plane structure.

    Subclasses carry domain-specific information (source provenance,
    spatial calibration, intensity scaling).  The tensor infrastructure
    reads only the abstract properties declared here.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def source_provenance(self) -> PlaneProvenance:
        """The provenance of this value's data planes."""

    @abstractmethod
    def axis_position(self, role: type) -> int | None:
        """Return the rank-relative position of the axis carrying ``role``."""


class PlaneProvenance(ABC):
    """Provenance of a tensor plane stack: where each plane came from.

    Subclasses carry domain-specific identity (source images, file paths,
    acquisition metadata).  The tensor infrastructure reads only these
    abstract properties and composition methods.
    """

    __slots__ = ()
    _default_provenance_cls: ClassVar[type[PlaneProvenance] | None] = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", None) and (
            PlaneProvenance._default_provenance_cls is None
        ):
            PlaneProvenance._default_provenance_cls = cls

    @classmethod
    def register_default_provenance(cls, provenance_cls: type[PlaneProvenance]) -> None:
        """Register the concrete provenance subclass used when composing empty inputs."""
        cls._default_provenance_cls = provenance_cls

    @classmethod
    def _resolve_composition_owner(
        cls,
        provenances: Sequence[PlaneProvenance],
        scalar_sources: Sequence[PlaneProvenance],
    ) -> type[PlaneProvenance]:
        if provenances:
            return type(provenances[0])
        if scalar_sources:
            return type(scalar_sources[0])
        if cls._default_provenance_cls is not None:
            return cls._default_provenance_cls
        raise RuntimeError(
            "No concrete PlaneProvenance subclass is registered for empty composition."
        )

    @classmethod
    def stack_provenances(
        cls,
        provenances: Sequence[PlaneProvenance],
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = True,
    ) -> PlaneProvenance:
        """Compose provenances polymorphically through their owning subclass's ``stack``."""
        owner = cls._resolve_composition_owner(provenances, scalar_sources)
        return owner.stack(
            provenances,
            scalar_sources=scalar_sources,
            preserve_single_topology=preserve_single_topology,
        )

    @classmethod
    def bundle_provenances(
        cls,
        provenances: Sequence[PlaneProvenance],
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = False,
    ) -> PlaneProvenance:
        """Compose provenances polymorphically through their owning subclass's ``bundle``."""
        owner = cls._resolve_composition_owner(provenances, scalar_sources)
        return owner.bundle(
            provenances,
            scalar_sources=scalar_sources,
            preserve_single_topology=preserve_single_topology,
        )

    @property
    @abstractmethod
    def source_plane_count(self) -> int:
        """How many planes this provenance covers."""

    @property
    @abstractmethod
    def source_image_names(self) -> tuple[str, ...]:
        """Alias names identifying each plane's data source."""

    @abstractmethod
    def for_source_plane(self, plane_index: int) -> Self:
        """Return the provenance of one selected plane."""

    @classmethod
    @abstractmethod
    def stack(
        cls,
        provenances: Sequence[PlaneProvenance],
        /,
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = True,
    ) -> PlaneProvenance:
        """Compose provenances by stacking planes along the leading axis."""

    @classmethod
    @abstractmethod
    def bundle(
        cls,
        provenances: Sequence[PlaneProvenance],
        /,
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = False,
    ) -> PlaneProvenance:
        """Compose provenances by bundling data-source planes."""
