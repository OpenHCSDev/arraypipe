"""Read-only projection and query behavior for SourceImageProvenance."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from arraypipe.axes.axis_declarations import Axis, AxisFamily
from arraypipe.artifacts.plane_provenance import PlaneProvenance
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
    SourceImageProvenanceIdentity,
    SourceProvenanceIdentity,
)
from arraypipe.source.source_image_provenance_planes import (
    PlaneSourceImageNamesLookup,
    RepresentedSourceImageNamesMixin,
    SourceImageProvenancePlanes,
)
from arraypipe.dataset_sources.source_matching import (
    SourceImageSetIdentity,
    SourceImageSetIdentityPolicy,
    source_component_metadata_raw_value,
    source_component_metadata_value,
)
from arraypipe.dataset_sources.source_metadata import (
    SourceMetadataFields,
    SourceMetadataScalar,
)


class SourceImageProvenanceProjectionsMixin(
    SourceImageIdentity,
    RepresentedSourceImageNamesMixin,
    PlaneProvenance,
    PlaneSourceImageNamesLookup,
):
    """Read-only identity, alias, plane-selection, and measurement queries for provenance."""

    __slots__ = ()

    _source_identity: SourceImageIdentity
    source_image_provenance_planes: SourceImageProvenancePlanes
    source_image_names: tuple[str, ...]
    _equality_identity: SourceImageProvenanceIdentity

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
