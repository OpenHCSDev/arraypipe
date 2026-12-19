"""Source-image provenance identity shared by runtime payload carriers."""

from __future__ import annotations

from arraypipe.artifacts.plane_provenance import PlaneProvenance

from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from inspect import signature
from pathlib import Path
from typing import Any, Generic, Self, TypeVar, get_type_hints

from arraypipe.util.field_spec import FieldSpec
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
    SourceProvenanceIdentity,
    common_source_component_metadata,
    common_source_path,
)
from arraypipe.source.source_image_provenance_planes import (
    RuntimeSourceImageProvenancePlane,
    SourceImageProvenanceContributor,
    SourceImageProvenancePlane,
    SourceImageProvenancePlanes,
)
from arraypipe.dataset_sources.source_metadata import SourceMetadataFields, SourceMetadataValue
from arraypipe.util.jsonable import Jsonable
from python_introspect import to_jsonable
from python_introspect.validation import validate_annotation_value
from arraypipe.axes.axis_declarations import Axis
from arraypipe.axes.axis_declarations import AxisFamily
from collections.abc import Iterable
from arraypipe.source.source_image_provenance_planes import PlaneSourceImageNamesLookup
from arraypipe.source.source_image_provenance_planes import RepresentedSourceImageNamesMixin
from arraypipe.source.source_image_identity import SourceImageProvenanceIdentity
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentity
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentityPolicy
from arraypipe.dataset_sources.source_metadata import SourceMetadataScalar
from arraypipe.dataset_sources.source_matching import source_component_metadata_raw_value
from arraypipe.dataset_sources.source_matching import source_component_metadata_value

SourceProvenanceInitValues = tuple[
    str | None,
    SourceComponentMetadata | None,
    SourceImageProvenancePlanes,
    tuple[str, ...],
]

SourceImageProvenanceAliasValueT = TypeVar("SourceImageProvenanceAliasValueT")


class SourceImageProvenance(
    SourceImageIdentity,
    RepresentedSourceImageNamesMixin,
    PlaneProvenance,
    PlaneSourceImageNamesLookup,
    Jsonable,
):
    """Source-image identity carried by image and object-label payloads."""

    _source_identity: SourceImageIdentity
    source_image_provenance_planes: SourceImageProvenancePlanes
    source_image_names: tuple[str, ...]
    _equality_identity: SourceImageProvenanceIdentity
    __slots__ = (
        "_source_identity",
        "source_image_provenance_planes",
        "source_image_names",
        "_equality_identity",
    )

    def to_jsonable(self):
        """Project the public constructor declaration, not cached identity internals."""
        return {
            name: to_jsonable(getattr(self, name))
            for name in signature(SourceImageProvenance).parameters
        }

    def __init__(
        self,
        source_path: str | None = None,
        source_component_metadata: SourceComponentMetadata | None = None,
        source_image_provenance_planes: SourceImageProvenancePlanes | None = None,
        source_image_names: tuple[str, ...] = (),
    ) -> None:
        SourceImageIdentity.__init__(self, source_path, source_component_metadata)
        self._source_identity = SourceImageIdentity(self.path, self.component_metadata)
        self.source_image_provenance_planes = (
            source_image_provenance_planes or SourceImageProvenancePlanes()
        )
        self.source_image_names = tuple(str(name) for name in source_image_names)
        self._equality_identity = (
            self._identity,
            self.source_image_provenance_planes.identity,
            self.source_image_names,
        )

    def as_runtime_plane(self) -> RuntimeSourceImageProvenancePlane:
        """Compose one scalar source, retaining its non-projectable contributors."""
        names = self.source_image_names
        contributors = self.source_image_provenance_planes.as_contributors(names).planes
        if len(names) > 1:
            raise ValueError(
                "Composed image payload provenance permits at most one "
                f"source alias per scalar plane, got {names!r}."
            )
        return RuntimeSourceImageProvenancePlane(
            SourceImageIdentity(self.source_path, self.source_component_metadata),
            contributors,
            names[0] if names else None,
        )

    @classmethod
    def _coerce_provenances(
        cls,
        sources: Sequence[PlaneProvenance],
    ) -> tuple[SourceImageProvenance, ...]:
        coerced: list[SourceImageProvenance] = []
        for source in sources:
            if not isinstance(source, SourceImageProvenance):
                raise TypeError(
                    f"{cls.__name__} composition requires SourceImageProvenance "
                    f"members, got {type(source).__name__}."
                )
            coerced.append(source)
        return tuple(coerced)

    @classmethod
    def stack(
        cls,
        sources: Sequence[PlaneProvenance],
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = True,
    ) -> Self:
        """Compose ordered runtime sources with their common scalar coordinates."""
        resolved_sources = cls._coerce_provenances(sources)
        resolved_scalars = (
            cls._coerce_provenances(scalar_sources)
            if scalar_sources
            else resolved_sources
        )
        return cls._compose(
            resolved_sources,
            resolved_scalars,
            preserve_single_topology=preserve_single_topology,
            bundle=False,
        )

    @classmethod
    def bundle(
        cls,
        sources: Sequence[PlaneProvenance],
        *,
        scalar_sources: Sequence[PlaneProvenance] = (),
        preserve_single_topology: bool = False,
    ) -> Self:
        """Compose same-slice sources, retaining nonconflicting partial coordinates."""
        resolved_sources = cls._coerce_provenances(sources)
        resolved_scalars = (
            cls._coerce_provenances(scalar_sources)
            if scalar_sources
            else resolved_sources
        )
        return cls._compose(
            resolved_sources,
            resolved_scalars,
            preserve_single_topology=preserve_single_topology,
            bundle=True,
        )

    @staticmethod
    def bundle_component_metadata(
        sources: Sequence[SourceImageProvenance],
        *,
        scalar_sources: Sequence[SourceImageProvenance] = (),
    ) -> SourceComponentMetadata | None:
        metadata = tuple(
            SourceMetadataFields.composition_snapshot(fields)
            for fields in SourceImageProvenance._composition_component_metadata(
                sources, scalar_sources or sources
            )
            if fields is not None
        )
        common: dict[str, SourceMetadataValue] = {}
        for name in set().union(*(fields.keys() for fields in metadata)):
            values = tuple(fields[name] for fields in metadata if name in fields)
            if values and all(value == values[0] for value in values):
                common[name] = values[0]
        if not common:
            return None
        return SourceMetadataFields.derived_common_snapshot(metadata, common)

    @staticmethod
    def _composition_component_metadata(
        sources: Sequence[SourceImageProvenance],
        scalar_sources: Sequence[SourceImageProvenance],
    ) -> tuple[SourceComponentMetadata | None, ...]:
        """Retain authored scalar coordinates before inheriting selected plane facts."""
        return tuple(
            (scalar.for_scalar_composition_component_metadata(selected))
            for scalar, selected in zip(scalar_sources, sources, strict=True)
        )

    @classmethod
    def _compose(
        cls,
        sources: tuple[SourceImageProvenance, ...],
        scalar_sources: Sequence[SourceImageProvenance],
        *,
        preserve_single_topology: bool,
        bundle: bool,
    ) -> Self:
        if not sources:
            raise ValueError("Source provenance composition cannot be empty.")
        planes = (
            sources[0].source_image_provenance_planes
            if preserve_single_topology
            and len(sources) == 1
            and sources[0].source_plane_count > 1
            else SourceImageProvenancePlanes(
                tuple(source.as_runtime_plane() for source in sources)
            )
        )
        component_metadata = (
            cls.bundle_component_metadata(sources, scalar_sources=scalar_sources)
            if bundle
            else common_source_component_metadata(
                cls._composition_component_metadata(sources, scalar_sources)
            )
        )
        present_paths = tuple(
            _item for source in sources for _item in source.for_source_compose()
        )
        return cls(
            source_path=common_source_path(present_paths),
            source_component_metadata=component_metadata,
            source_image_provenance_planes=planes,
            source_image_names=planes.runtime_source_image_names,
        )

    @classmethod
    def from_init_values(
        cls,
        values: SourceProvenanceInitValues,
    ) -> SourceImageProvenance:
        return cls(*values)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> SourceImageProvenance:
        """Decode constructor-owned facts, retaining nominal contributor records."""
        parameters = signature(cls).parameters
        unknown = set(values) - set(parameters)
        if unknown:
            raise ValueError(f"Unknown source provenance fields: {sorted(unknown)!r}.")
        decoded = dict(values)
        plane_field = "source_image_provenance_planes"
        if plane_field in decoded:
            decoded[plane_field] = SourceImageProvenancePlanes.from_mapping(
                decoded[plane_field]
            )
        result = cls(**decoded)
        annotations = get_type_hints(cls.__init__)
        for name in parameters:
            validate_annotation_value(
                annotations[name], getattr(result, name), path=f"{cls.__name__}.{name}"
            )
        return result

    def for_source_plane(self, plane_index: int) -> SourceImageProvenance:
        if self.source_plane_count == 0:
            return type(self)(
                source_path=self.source_identity.path,
                source_component_metadata=self.source_identity.component_metadata,
                source_image_provenance_planes=self.source_image_provenance_planes,
                source_image_names=self.source_image_names_for_planes((plane_index,)),
            )
        provenance_plane = self.source_image_provenance_planes.plane(plane_index)
        source_identity = provenance_plane.source_identity.with_missing_from(
            self.source_identity
        )
        return type(self)(
            source_path=source_identity.path,
            source_component_metadata=source_identity.component_metadata,
            source_image_provenance_planes=SourceImageProvenancePlanes(
                provenance_plane.contributors
            ),
            source_image_names=self.source_image_names_for_plane(plane_index),
        )

    def for_source_planes(
        self, plane_indices: Sequence[int]
    ) -> SourceImageProvenance:
        """Return provenance represented by a grouped set of source planes."""
        normalized_indices = tuple(int(index) for index in plane_indices)
        if self.source_plane_count == 0:
            return type(self)(
                source_path=self.source_identity.path,
                source_component_metadata=self.source_identity.component_metadata,
                source_image_provenance_planes=self.source_image_provenance_planes,
                source_image_names=self.source_image_names_for_planes(
                    normalized_indices
                ),
            )
        if len(normalized_indices) == 1:
            return self.for_source_plane(normalized_indices[0])
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=(
                self.source_image_provenance_planes.select(
                    normalized_indices
                ).with_missing_from(
                    SourceImageProvenancePlanes.from_components(
                        paths=(self.source_identity.path,) * len(normalized_indices),
                        component_metadata=(self.source_identity.component_metadata,)
                        * len(normalized_indices),
                    )
                )
            ),
            source_image_names=self.source_image_names_for_planes(normalized_indices),
        )

    def for_source_image(self, source_image_name: str) -> SourceImageProvenance:
        """Project one exact named source while preserving its runtime plane axis."""

        normalized_name = str(source_image_name).strip()
        if not normalized_name:
            raise ValueError("Source-image provenance projection requires a name.")
        plane_selection = self.source_plane_selection(normalized_name)
        if plane_selection is None:
            raise ValueError(
                f"Source provenance does not represent {normalized_name!r}; "
                f"available names are {self.represented_source_image_names!r}."
            )
        if not plane_selection:
            contributors = tuple(
                contributor
                for contributor in self.source_image_provenance_planes.contributors
                if contributor.source_image_name == normalized_name
            )
            if normalized_name in self.source_image_names:
                source_identity = self.source_identity
            elif len(contributors) == 1:
                source_identity = contributors[0].source_identity
            else:
                raise ValueError(
                    "Scalar source provenance must declare exactly one identity for "
                    f"source image {normalized_name!r}; found {len(contributors)}."
                )
            return type(self)(
                source_path=source_identity.path,
                source_component_metadata=source_identity.component_metadata,
                source_image_names=(normalized_name,),
            )

        declared_names = self.source_image_names
        projected_planes: list[RuntimeSourceImageProvenancePlane] = []
        for plane_index in plane_selection:
            plane = self.source_image_provenance_planes.plane(plane_index)
            declared_name = (
                declared_names[0]
                if len(declared_names) == 1
                else (
                    declared_names[plane_index]
                    if len(declared_names) == self.source_plane_count
                    else None
                )
            )
            source_identity = (
                plane.source_identity
                if declared_name == normalized_name
                else plane.source_identity_for_name(normalized_name)
            )
            projected_planes.append(
                RuntimeSourceImageProvenancePlane(
                    source_identity,
                    source_image_name=normalized_name,
                )
            )
        return type(self)(
            source_image_provenance_planes=SourceImageProvenancePlanes(
                tuple(projected_planes)
            ),
            source_image_names=(normalized_name,),
        ).with_common_scalar_identity_from_planes()

    def source_image_names_for_planes(
        self,
        plane_indices: Sequence[int],
    ) -> tuple[str, ...]:
        """Return aliases represented by selected provenance planes."""
        normalized_indices = tuple(int(index) for index in plane_indices)
        if not normalized_indices:
            return ()
        if len(self.source_image_names) <= max(normalized_indices):
            return self.source_image_names
        return tuple(self.source_image_names[index] for index in normalized_indices)

    def identity(self) -> SourceProvenanceIdentity:
        return self.source_identity.identity

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SourceImageProvenance):
            return NotImplemented
        return self.equality_identity == other.equality_identity

    def with_missing_from(self, fallback: Self) -> Self:
        source_identity = self.source_identity.with_missing_from(
            fallback.source_identity
        )
        return type(self)(
            source_path=source_identity.path,
            source_component_metadata=source_identity.component_metadata,
            source_image_provenance_planes=(
                self.source_image_provenance_planes.with_missing_from(
                    fallback.source_image_provenance_planes
                )
            ),
            source_image_names=(
                self.source_image_names
                if self.source_image_names
                else fallback.source_image_names
            ),
        )

    def with_source_path(self, value: str | None) -> Self:
        """Return provenance with only the scalar source path replaced."""
        return type(self)(
            source_path=value,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=self.source_image_provenance_planes,
            source_image_names=self.source_image_names,
        )

    def with_source_component_metadata(
        self,
        value: SourceComponentMetadata | None,
    ) -> Self:
        """Return provenance with only the scalar component metadata replaced."""
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=value,
            source_image_provenance_planes=self.source_image_provenance_planes,
            source_image_names=self.source_image_names,
        )

    def with_source_image_provenance_planes(
        self,
        value: SourceImageProvenancePlanes,
    ) -> Self:
        """Return provenance with only the per-plane identities replaced."""
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=value,
            source_image_names=self.source_image_names,
        )

    def with_source_image_names(self, value: tuple[str, ...]) -> Self:
        """Return provenance with only source-image aliases replaced."""
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=self.source_image_provenance_planes,
            source_image_names=value,
        )

    def with_derived_source_image_names(self, value: tuple[str, ...]) -> Self:
        """Name a derived image without discarding its scalar source names."""

        names = tuple(str(name) for name in value)
        provenance_planes = self.source_image_provenance_planes
        if self.source_plane_count and names:
            if len(names) not in (1, self.source_plane_count):
                raise ValueError(
                    "Derived image names must contain one shared name or exactly "
                    "one name per runtime plane: "
                    f"{len(names)} name(s) for {self.source_plane_count} plane(s)."
                )
            plane_names = (
                names * self.source_plane_count if len(names) == 1 else names
            )
            renamed_planes: list[SourceImageProvenancePlane] = []
            runtime_index = 0
            for plane in provenance_planes.planes:
                runtime_index = plane.handle_with_derived_source_image_names(
                    renamed_planes, runtime_index, self, plane_names
                )
            provenance_planes = type(provenance_planes)(tuple(renamed_planes))
        if self.source_plane_count == 0:
            represented_names = frozenset(
                provenance_planes.represented_source_image_names
            )
            retained_names = tuple(
                name
                for name in self.source_image_names
                if name not in names and name not in represented_names
            )
            if retained_names:
                provenance_planes = type(provenance_planes)(
                    (
                        *provenance_planes.planes,
                        *(
                            SourceImageProvenanceContributor(
                                self.source_identity,
                                source_image_name=name,
                            )
                            for name in retained_names
                        ),
                    )
                )
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=provenance_planes,
            source_image_names=names,
        )

    def with_runtime_planes_as_contributors(self) -> Self:
        """Reclassify a removed runtime axis without losing source identities."""
        if self.source_plane_count == 0:
            return self
        contributor_planes = self.source_image_provenance_planes.as_contributors(
            self.source_image_names
        )
        if not contributor_planes.planes and (
            self.source_identity.addressable or len(self.source_image_names) == 1
        ):
            contributor_planes = SourceImageProvenancePlanes(
                (
                    SourceImageProvenanceContributor(
                        self.source_identity,
                        source_image_name=(
                            self.source_image_names[0]
                            if self.source_image_names
                            else None
                        ),
                    ),
                )
            )
        return type(self)(
            source_path=self.source_identity.path,
            source_component_metadata=self.source_identity.component_metadata,
            source_image_provenance_planes=contributor_planes,
            source_image_names=(),
        )

    def with_common_scalar_identity_from_planes(self) -> Self:
        """Return provenance whose scalar identity is common to all planes."""
        if not self.source_image_provenance_planes.has_values:
            return self
        return type(self)(
            source_path=common_source_path(self.source_image_provenance_planes.paths),
            source_component_metadata=common_source_component_metadata(
                self.source_image_provenance_planes.component_metadata
            ),
            source_image_provenance_planes=self.source_image_provenance_planes,
            source_image_names=self.source_image_names,
        )

    @property
    def source_component_identity(self) -> tuple[tuple[str, str], ...] | None:
        return self.source_identity.identity[1]

    def for_named_source_source_metadata_measurement_rows(
        self, file_values: dict[str, str], image_subject, dialect, name
    ) -> None:
        """Handle named_source presence for _source_metadata_measurement_rows."""
        if self.source_path is None:
            return
        file_values.update(
            (
                (
                    dialect.for_subject(image_subject)
                    .source_measurement_field(FieldSpec(field, str))
                    .name,
                    value,
                )
                for field, value in dialect.for_source_image(name)
                .file_values(Path(self.source_path))
                .items()
            )
        )

    def for_provenance_source_metadata_measurement_rows(self):
        """Handle provenance presence for _source_metadata_measurement_rows."""
        return Path(self.source_path) if self.source_path is not None else None

    def for_scalar_composition_component_metadata(self, selected):
        """Handle scalar presence for SourceImageProvenance._composition_component_metadata."""
        return (
            self.source_component_metadata
            if self.source_component_metadata is not None
            else selected.source_component_metadata
        )

    def for_source_compose(self):
        """Handle source presence for SourceImageProvenance._compose."""
        if self.source_path is not None:
            yield self.source_path

    def projected_component_metadata_rows(self) -> tuple[SourceComponentMetadata, ...]:
        """Return per-plane component metadata rows, falling back to scalar provenance."""
        plane_metadata = self.source_image_provenance_planes.runtime_component_metadata
        if plane_metadata:
            return tuple(row for row in plane_metadata if row is not None)
        if self.source_component_metadata is not None:
            return (self.source_component_metadata,)
        return ()

    @property
    def source_identity(self) -> SourceImageIdentity:
        return self._source_identity

    @property
    def source_path(self) -> str | None:
        return self.path

    @property
    def source_component_metadata(self) -> SourceComponentMetadata | None:
        return self.component_metadata

    @property
    def has_values(self) -> bool:
        return any(
            (
                self.source_identity.addressable,
                self.source_image_provenance_planes.has_values,
                bool(self.source_image_names),
            )
        )

    @property
    def source_plane_count(self) -> int:
        return self.source_image_provenance_planes.count

    @property
    def represented_source_image_names(self) -> tuple[str, ...]:
        """Return every source alias carried by runtime planes or contributors."""

        return tuple(
            dict.fromkeys(
                (
                    *self.source_image_names,
                    *self.source_image_provenance_planes.represented_source_image_names,
                )
            )
        )

    @property
    def represented_source_identities(self) -> tuple[SourceImageIdentity, ...]:
        """Return exact addressable leaf identities represented by this payload."""

        identities: list[SourceImageIdentity] = []
        for plane in self.source_image_provenance_planes.planes:
            represented = (
                tuple(
                    contributor.source_identity.with_missing_from(plane.source_identity)
                    for contributor in plane.contributors
                )
                if plane.contributors
                else (plane.source_identity,)
            )
            for identity in represented:
                resolved = identity.with_missing_from(self.source_identity)
                if resolved.addressable:
                    identities.append(resolved)
        if not identities and self.source_identity.addressable:
            identities.append(self.source_identity)

        unique: list[SourceImageIdentity] = []
        seen: set[SourceProvenanceIdentity] = set()
        for identity in identities:
            if identity.identity in seen:
                continue
            seen.add(identity.identity)
            unique.append(identity)
        return tuple(unique)

    @property
    def plane_count_sources(self) -> tuple[int, ...]:
        return self.source_image_provenance_planes.plane_count_sources

    @property
    def scalar_source_identity(self) -> SourceImageIdentity:
        """Return scalar source identity without collapsing multi-plane provenance."""
        if self.source_image_provenance_planes.count == 1:
            return self.source_identity.with_missing_from(
                self.source_image_provenance_planes.plane(0).source_identity
            )
        return self.source_identity

    def required_scalar_components(
        self, component_order: Iterable[str]
    ) -> tuple[str, ...]:
        """Exclude only coordinates proven reduced into pixel contributors.

        Contributors do not own a projectable runtime axis. A component that
        varies across the contributors of one pixel group therefore has no
        scalar address on the derived image; one that varies only between
        runtime planes is that plane axis. Absent or incomplete contributor
        evidence cannot exempt an acquired plane from its required coordinates.
        """
        scalar_components = SourceMetadataFields.component_domains(
            self.scalar_source_identity.component_metadata or {}
        )
        reduced = set()
        for contributors in self.source_image_provenance_planes.contributor_groups:
            domains = tuple(
                SourceMetadataFields.component_domains(
                    item.source_identity.component_metadata or {}
                )
                for item in contributors
            )
            for component in AxisFamily.active().axes:
                if component in scalar_components or len(domains) < 2:
                    continue
                if not all(len(values.get(component, ())) == 1 for values in domains):
                    continue
                if len({values[component][0] for values in domains}) > 1:
                    reduced.add(component.name)
        return tuple(
            component for component in component_order if component not in reduced
        )

    def image_set_axis(
        self,
        policy: SourceImageSetIdentityPolicy,
    ) -> tuple[frozenset[SourceImageSetIdentity], ...]:
        """Return distinct image-set identities in runtime plane order."""
        identities = tuple(
            self.source_image_provenance_planes.plane(index)
            .source_identity.with_missing_from(self.source_identity)
            .image_set_identities(policy)
            for index in range(self.source_plane_count)
        )
        if not identities:
            identities = (self.source_identity.image_set_identities(policy),)
        return tuple(dict.fromkeys(identity for identity in identities if identity))

    def component_metadata_for_plane(
        self, plane_index: int
    ) -> SourceComponentMetadata | None:
        """Read current plane coordinates with their scalar source fallback."""
        if not self.source_plane_count:
            return self.source_component_metadata
        return self.source_image_provenance_planes.plane(
            plane_index
        ).source_identity.component_metadata_with_missing_from(self.source_identity)

    def varying_plane_component_values(
        self,
        components: Sequence[type[Axis]],
    ) -> dict[str, tuple[SourceMetadataScalar, ...]]:
        """Return exact component values that vary across declared source planes."""
        if not components or self.source_plane_count <= 1:
            return {}
        metadata_by_plane = tuple(
            self.component_metadata_for_plane(index) or {}
            for index in range(self.source_plane_count)
        )
        values_by_component: dict[str, tuple[SourceMetadataScalar, ...]] = {}
        for component in components:
            raw_values = tuple(
                source_component_metadata_raw_value(
                    metadata,
                    component,
                )
                for metadata in metadata_by_plane
            )
            if any(value is None for value in raw_values):
                continue
            present_values = tuple(
                value for value in raw_values if value is not None
            )
            if len(frozenset(present_values)) > 1:
                values_by_component[component.name] = present_values
        return values_by_component

    def require_common_component_values(
        self,
        components: Sequence[type[Axis]],
    ) -> tuple[tuple[type[Axis], str], ...]:
        """Return fixed component values shared by every represented source plane."""

        if not components:
            return ()
        metadata_by_plane = (
            tuple(
                self.component_metadata_for_plane(index) or {}
                for index in range(self.source_plane_count)
            )
            if self.source_plane_count
            else (self.source_component_metadata or {},)
        )
        values: list[tuple[type[Axis], str]] = []
        for component in components:
            metadata_values = tuple(
                source_component_metadata_value(
                    metadata,
                    component,
                )
                for metadata in metadata_by_plane
            )
            if any(value is None for value in metadata_values):
                raise ValueError(
                    "Source provenance does not declare component "
                    f"{component.name!r} on every represented plane."
                )
            present_values = tuple(
                value for value in metadata_values if value is not None
            )
            unique_values = tuple(dict.fromkeys(present_values))
            if len(unique_values) != 1:
                raise ValueError(
                    f"Source provenance component {component.name!r} is not fixed: "
                    f"{unique_values!r}."
                )
            values.append((component, unique_values[0]))
        return tuple(values)

    def source_image_names_for_plane(self, plane_index: int) -> tuple[str, ...]:
        """Return source-image aliases represented by a selected provenance plane."""
        plane_name = self.source_image_provenance_planes.plane(
            plane_index
        ).source_image_name
        if plane_name is not None:
            return (plane_name,)
        if len(self.source_image_names) <= plane_index:
            return self.source_image_names
        return (self.source_image_names[plane_index],)

    def source_plane_selection(
        self,
        source_image_name: str,
    ) -> tuple[int, ...] | None:
        """Return planes representing one declared source image name.

        An empty tuple denotes a matching scalar provenance value. ``None``
        denotes that this provenance does not represent the requested name.
        """

        if self.source_plane_count == 0:
            return (
                ()
                if source_image_name in self.represented_source_image_names
                else None
            )
        if self.source_image_names:
            if len(self.source_image_names) == 1:
                if source_image_name == self.source_image_names[0]:
                    return tuple(range(self.source_plane_count))
            elif len(self.source_image_names) == self.source_plane_count:
                declared_selection = tuple(
                    plane_index
                    for plane_index, declared_name in enumerate(
                        self.source_image_names
                    )
                    if source_image_name == declared_name
                )
                if declared_selection:
                    return declared_selection
            else:
                raise ValueError(
                    "Source-image names must contain one shared name or exactly "
                    "one name per runtime plane: "
                    f"{len(self.source_image_names)} name(s) for "
                    f"{self.source_plane_count} plane(s)."
                )
        matching_planes = tuple(
            plane_index
            for plane_index in range(self.source_plane_count)
            if source_image_name
            in self.source_image_provenance_planes.plane(
                plane_index
            ).represented_source_image_names
        )
        return matching_planes or None

    def source_alias_plane_index(
        self,
        source_aliases: Sequence[str],
        axis_size: int,
    ) -> int | None:
        """Return the one plane selected by one exact source alias."""

        aliases = tuple(dict.fromkeys(str(alias) for alias in source_aliases))
        if len(aliases) != 1:
            return None
        selection = self.source_plane_selection(aliases[0])
        if selection is None or len(selection) != 1:
            return None
        plane_index = selection[0]
        return plane_index if plane_index < axis_size else None

    @property
    def equality_identity(self) -> SourceImageProvenanceIdentity:
        """Return every semantic field that defines this provenance value."""
        return self._equality_identity


@dataclass(frozen=True, slots=True)
class SourceImageProvenanceAlias(Generic[SourceImageProvenanceAliasValueT]):
    """Descriptor for scalar aliases backed by the source-provenance carrier."""

    getter: Callable[[SourceImageProvenance], SourceImageProvenanceAliasValueT]
    setter: Callable[
        [SourceImageProvenance, SourceImageProvenanceAliasValueT],
        SourceImageProvenance,
    ]

    def __get__(
        self,
        instance: SourceImageProvenanceFields | None,
        _owner: type[SourceImageProvenanceFields],
    ) -> SourceImageProvenanceAliasValueT | Self:
        if instance is None:
            return self
        provenance = instance.source_provenance
        return self.getter(provenance)

    def __set__(
        self,
        instance: SourceImageProvenanceFields,
        value: SourceImageProvenanceAliasValueT,
    ) -> None:
        instance.source_provenance = self.setter(instance.source_provenance, value)


@dataclass(kw_only=True)
class SourceImageProvenanceFields:
    """Source-image provenance fields shared by image and object-label carriers."""

    source_provenance: SourceImageProvenance = field(
        default_factory=SourceImageProvenance
    )
    source_path: InitVar[str | None] = None
    source_component_metadata: InitVar[SourceComponentMetadata | None] = None
    source_image_provenance_planes: InitVar[SourceImageProvenancePlanes | None] = None
    source_image_names: InitVar[tuple[str, ...]] = ()

    @classmethod
    def coerce_optional(cls, value: object) -> SourceImageProvenanceFields | None:
        return value if isinstance(value, cls) else None

    def absorb_explicit_source_provenance(
        self,
        values: SourceProvenanceInitValues,
    ) -> None:
        """Decode authored aliases once, leaving absent constructor facts absent."""
        if all(
            value is default
            for value, default in zip(
                values, SourceImageProvenance.__init__.__defaults__, strict=True
            )
        ):
            return
        explicit = SourceImageProvenance.from_init_values(values)
        if not explicit.has_values:
            return
        self.source_provenance = explicit.with_missing_from(self.source_provenance)

    def normalize_source_provenance_fields(self) -> None:
        self.source_provenance = SourceImageProvenance(
            self.source_provenance.source_path,
            self.source_provenance.source_component_metadata,
            self.source_provenance.source_image_provenance_planes,
            self.source_provenance.source_image_names,
        )

    def replace_fields(self, **changes: Any) -> Self:
        """Replace dataclass fields without replaying provenance alias values."""
        return replace(
            self,
            **{
                "source_path": None,
                "source_component_metadata": None,
                "source_image_provenance_planes": None,
                "source_image_names": (),
                **changes,
            },
        )


SourceImageProvenanceFields.source_path = SourceImageProvenanceAlias(
    lambda provenance: provenance.source_path,
    SourceImageProvenance.with_source_path,
)
SourceImageProvenanceFields.source_component_metadata = SourceImageProvenanceAlias(
    lambda provenance: provenance.source_component_metadata,
    SourceImageProvenance.with_source_component_metadata,
)
SourceImageProvenanceFields.source_image_provenance_planes = SourceImageProvenanceAlias(
    lambda provenance: provenance.source_image_provenance_planes,
    SourceImageProvenance.with_source_image_provenance_planes,
)
SourceImageProvenanceFields.source_image_names = SourceImageProvenanceAlias(
    lambda provenance: provenance.source_image_names,
    SourceImageProvenance.with_source_image_names,
)
