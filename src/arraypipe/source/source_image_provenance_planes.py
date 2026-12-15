"""Nominal per-plane and pixel-contributor source-image provenance carriers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any, ClassVar, Self

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.dataset_sources.common_runtime_value import SourceContextFallbackMergeMixin
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
    SourceImageProvenancePlaneIdentity,
)
from arraypipe.dataset_sources.source_metadata import SourceMetadataScalar
from arraypipe.util.jsonable import MappingJsonable
from metaclass_registry import AutoRegisterMeta
from python_introspect import to_jsonable
from python_introspect.validation import validate_annotation_value

SourceImageProvenancePlanePathValues = tuple[str | None, ...]
SourceImageProvenancePlaneMetadataValues = tuple[SourceComponentMetadata | None, ...]


def _tuple_value(values: tuple[Any, ...], index: int) -> Any | None:
    if 0 <= index < len(values):
        return values[index]
    return None


@dataclass(frozen=True, slots=True)
class _FactoredProvenanceWire:
    """Factored wire container pairing deduplicated identities with plane records."""

    identities: Sequence[Mapping[str, Any]]
    planes: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class _ProvenancePlaneMapping:
    identity_kind: str | None
    source_image_name: str | None = None
    contributors: Sequence[Mapping[str, Any]] = ()
    identity: int | None = None


class RepresentedSourceImageNamesMixin(ABC):
    """Nominal contract for provenance values exposing represented source-image aliases."""

    __slots__ = ()

    @property
    @abstractmethod
    def represented_source_image_names(self) -> tuple[str, ...]:
        """Return every source-image alias represented by this provenance value."""


class PlaneSourceImageNamesLookup(ABC):
    """Nominal lookup of represented source-image aliases by runtime plane index."""

    __slots__ = ()

    @abstractmethod
    def source_image_names_for_plane(self, plane_index: int) -> tuple[str, ...]:
        """Return source-image aliases represented by a selected provenance plane."""


@dataclass(slots=True)
class SourceImageProvenancePlane(
    SourceContextFallbackMergeMixin,
    RepresentedSourceImageNamesMixin,
    metaclass=AutoRegisterMeta,
):
    """Nominal source identity contributing to a runtime image payload."""

    __registry_key__ = "identity_kind"
    __skip_if_no_key__ = True
    __registry__: ClassVar[dict[str, type[SourceImageProvenancePlane]]]
    identity_kind: ClassVar[str | None] = None
    source_identity: SourceImageIdentity = field(default_factory=SourceImageIdentity)
    contributors: tuple[SourceImageProvenanceContributor, ...] = ()
    source_image_name: str | None = None

    def __post_init__(self) -> None:
        self.contributors = tuple(self.contributors)

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        identities: Sequence[Mapping[str, Any]] | None = None,
    ) -> SourceImageProvenancePlane:
        """Decode nominal planes from current references or historic flat facts."""
        if not isinstance(values, Mapping):
            raise TypeError("Source provenance plane must be a mapping.")
        allowed_fields = {"identity_kind", "source_image_name", "contributors"}
        allowed_fields.update(
            {"path", "component_metadata"} if identities is None else {"identity"}
        )
        unknown = set(values) - allowed_fields
        if unknown:
            raise ValueError(f"Unknown provenance plane fields: {sorted(unknown)!r}.")
        decoded = _ProvenancePlaneMapping(
            identity_kind=values.get(
                "identity_kind",
                RuntimeSourceImageProvenancePlane.identity_kind
                if identities is None
                else None,
            ),
            source_image_name=values.get("source_image_name"),
            contributors=values.get("contributors", ()),
            identity=values.get("identity"),
        )
        kind = decoded.identity_kind
        if not isinstance(kind, str) or kind not in cls.__registry__:
            raise ValueError(f"Unknown source-image provenance identity kind {kind!r}.")
        name = decoded.source_image_name
        validate_annotation_value(
            str | None, name, path="SourceProvenancePlane.source_image_name"
        )
        contributors = decoded.contributors
        if not isinstance(contributors, Sequence) or isinstance(
            contributors, (str, bytes, bytearray)
        ):
            raise TypeError("Source provenance contributors must be a sequence.")
        facts: Mapping[str, Any]
        if identities is None:
            facts = {
                key: values[key]
                for key in ("path", "component_metadata")
                if key in values
            }
        else:
            index = decoded.identity
            if type(index) is not int or not 0 <= index < len(identities):
                raise ValueError(
                    f"Invalid source-image provenance identity index {index!r}."
                )
            facts = identities[index]
        decoded_contributors: list[SourceImageProvenanceContributor] = []
        for item in contributors:
            decoded_item = cls.from_mapping(item, identities)
            if not isinstance(decoded_item, SourceImageProvenanceContributor):
                raise TypeError(
                    "Source provenance contributors must decode to SourceImageProvenanceContributor."
                )
            decoded_contributors.append(decoded_item)
        return cls.__registry__[kind](
            SourceImageIdentity.from_mapping(facts),
            tuple(decoded_contributors),
            name,
        )

    @property
    def addressable(self) -> bool:
        return self.source_identity.addressable or (
            bool(self.contributors)
            and all(contributor.addressable for contributor in self.contributors)
        )

    @property
    def represented_source_image_names(self) -> tuple[str, ...]:
        """Return every source-image name represented by this plane."""

        return tuple(
            dict.fromkeys(
                name
                for name in (
                    self.source_image_name,
                    *(
                        contributor.source_image_name
                        for contributor in self.contributors
                    ),
                )
                if name is not None
            )
        )

    @property
    def identity(self) -> SourceImageProvenancePlaneIdentity:
        if self.identity_kind is None:
            raise TypeError(
                f"{type(self).__name__} has no source-provenance identity kind."
            )
        return (
            self.identity_kind,
            self.source_identity.identity,
            self.source_image_name,
            tuple(contributor.identity for contributor in self.contributors),
        )

    def source_identity_for_name(self, source_image_name: str) -> SourceImageIdentity:
        """Return the exact source identity owned by one declared image name."""

        if self.source_image_name == source_image_name:
            return self.source_identity
        matches = tuple(
            contributor.source_identity
            for contributor in self.contributors
            if contributor.source_image_name == source_image_name
        )
        if len(matches) != 1:
            raise ValueError(
                "Source provenance plane must declare exactly one identity for "
                f"source image {source_image_name!r}; found {len(matches)} in "
                f"{self.represented_source_image_names!r}."
            )
        return matches[0]

    def with_missing_from(
        self,
        fallback: SourceImageProvenancePlane,
    ) -> SourceImageProvenancePlane:
        return type(self)(
            self.source_identity.with_missing_from(fallback.source_identity),
            self.contributors or fallback.contributors,
            self.source_image_name or fallback.source_image_name,
        )

    def handle_contributors(self) -> tuple[SourceImageProvenanceContributor, ...]:
        """Dispatch behavior for contributors."""
        return self.contributors

    def handle_as_contributors(
        self,
        contributors: list[SourceImageProvenanceContributor],
        runtime_index: int,
        names: tuple[str, ...],
    ) -> int:
        """Dispatch behavior for as_contributors."""
        if self.contributors:
            contributors.extend(self.contributors)
        else:
            source_image_name = (
                names[runtime_index]
                if runtime_index < len(names)
                else self.source_image_name
            )
            contributors.append(
                SourceImageProvenanceContributor(
                    self.source_identity, source_image_name=source_image_name
                )
            )
        runtime_index += 1
        return runtime_index

    def handle_with_derived_source_image_names(
        self,
        renamed_planes: list[SourceImageProvenancePlane],
        runtime_index: int,
        owner: PlaneSourceImageNamesLookup,
        plane_names: tuple[str, ...],
    ) -> int:
        """Dispatch behavior for with_derived_source_image_names."""
        contributors = self.contributors
        contributor_names = {
            contributor.source_image_name for contributor in contributors
        }
        prior_plane_names = owner.source_image_names_for_plane(runtime_index)
        for prior_plane_name in prior_plane_names:
            if (
                prior_plane_name == plane_names[runtime_index]
                or prior_plane_name in contributor_names
            ):
                continue
            contributors = (
                *contributors,
                SourceImageProvenanceContributor(
                    self.source_identity, source_image_name=prior_plane_name
                ),
            )
            contributor_names.add(prior_plane_name)
        renamed_planes.append(
            RuntimeSourceImageProvenancePlane(
                self.source_identity, contributors, plane_names[runtime_index]
            )
        )
        runtime_index += 1
        return runtime_index

    def named_address_key(self) -> tuple[str, str | None] | None:
        """Return ``(source_image_name, path)`` when this plane has a named addressable source."""
        if self.source_image_name is None or not self.source_identity.addressable:
            return None
        return (self.source_image_name, self.source_identity.path)

    def runtime_planes_tuple(self) -> tuple[RuntimeSourceImageProvenancePlane, ...]:
        """Return this plane as a 1-tuple when it owns a projectable runtime plane."""
        return ()


@dataclass(slots=True)
class RuntimeSourceImageProvenancePlane(SourceImageProvenancePlane):
    """Source identity owned by one projectable runtime payload plane."""

    identity_kind = "runtime_plane"

    def runtime_planes_tuple(self) -> tuple[RuntimeSourceImageProvenancePlane, ...]:
        return (self,)


@dataclass(slots=True)
class SourceImageProvenanceContributor(SourceImageProvenancePlane):
    """Source identity contributing pixels without owning a runtime plane."""

    identity_kind = "pixel_contributor"

    def __post_init__(self) -> None:
        SourceImageProvenancePlane.__post_init__(self)
        if self.contributors:
            raise ValueError(
                "Source-image pixel contributors cannot contain nested contributors."
            )

    def with_missing_from(
        self,
        fallback: SourceImageProvenancePlane,
    ) -> SourceImageProvenanceContributor:
        """Fill this leaf contributor without importing fallback topology."""

        return type(self)(
            self.source_identity.with_missing_from(fallback.source_identity),
            source_image_name=self.source_image_name or fallback.source_image_name,
        )

    def handle_contributors(self) -> tuple[SourceImageProvenanceContributor, ...]:
        return (self,)

    def handle_as_contributors(
        self,
        contributors: list[SourceImageProvenanceContributor],
        runtime_index: int,
        names: tuple[str, ...],
    ) -> int:
        contributors.append(self)
        return runtime_index

    def handle_with_derived_source_image_names(
        self,
        renamed_planes: list[SourceImageProvenancePlane],
        runtime_index: int,
        owner: PlaneSourceImageNamesLookup,
        plane_names: tuple[str, ...],
    ) -> int:
        renamed_planes.append(self)
        return runtime_index


@dataclass(slots=True)
class SourceImageProvenancePlanes(
    SourceContextFallbackMergeMixin,
    RepresentedSourceImageNamesMixin,
    MappingJsonable,
):
    """Nominal carrier for runtime-plane and pixel-contributor provenance."""

    planes: tuple[SourceImageProvenancePlane, ...] = ()
    _paths: SourceImageProvenancePlanePathValues = field(init=False, repr=False)
    _component_metadata: SourceImageProvenancePlaneMetadataValues = field(
        init=False,
        repr=False,
    )
    _identity: tuple[SourceImageProvenancePlaneIdentity, ...] = field(
        init=False,
        repr=False,
    )
    _runtime_planes: tuple[RuntimeSourceImageProvenancePlane, ...] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.planes = tuple(self.planes)
        invalid_plane_types = tuple(
            type(plane).__name__
            for plane in self.planes
            if not isinstance(plane, SourceImageProvenancePlane)
        )
        if invalid_plane_types:
            raise TypeError(
                "Source-image provenance planes must use the nominal "
                "SourceImageProvenancePlane hierarchy, got "
                f"{invalid_plane_types!r}."
            )
        self._paths = tuple(plane.source_identity.path for plane in self.planes)
        self._component_metadata = tuple(
            plane.source_identity.component_metadata for plane in self.planes
        )
        self._identity = tuple(plane.identity for plane in self.planes)
        self._runtime_planes = tuple(
            runtime_plane
            for plane in self.planes
            for runtime_plane in plane.runtime_planes_tuple()
        )

    @staticmethod
    def _identities_from_components(
        *,
        paths: SourceImageProvenancePlanePathValues = (),
        component_metadata: SourceImageProvenancePlaneMetadataValues = (),
    ) -> tuple[SourceImageIdentity, ...]:
        count = max(len(paths), len(component_metadata), 0)
        return tuple(
            SourceImageIdentity(
                path=_tuple_value(paths, index),
                component_metadata=_tuple_value(component_metadata, index),
            )
            for index in range(count)
        )

    @staticmethod
    def _is_complete_disjoint_component_domain(
        fixed_components: SourceComponentMetadata,
        aggregate_components: Mapping[str, Sequence[SourceMetadataScalar]],
        component_names: frozenset[str],
    ) -> bool:
        if len(aggregate_components) != 1:
            return False
        fixed_keys = set(fixed_components)
        aggregate_keys = set(aggregate_components)
        return not (fixed_keys & aggregate_keys) and (
            fixed_keys | aggregate_keys == component_names
        )

    @staticmethod
    def _has_unique_coordinate_values(
        values: tuple[SourceMetadataScalar, ...],
        plane_count: int,
    ) -> bool:
        if len(values) != plane_count or len(set(values)) != plane_count:
            return False
        return len(set(map(str, values))) == plane_count

    @classmethod
    def from_components(
        cls,
        *,
        paths: SourceImageProvenancePlanePathValues = (),
        component_metadata: SourceImageProvenancePlaneMetadataValues = (),
    ) -> SourceImageProvenancePlanes:
        return cls(
            tuple(
                RuntimeSourceImageProvenancePlane(identity)
                for identity in cls._identities_from_components(
                    paths=paths,
                    component_metadata=component_metadata,
                )
            )
        )

    @classmethod
    def from_component_domain(
        cls,
        *,
        path: str,
        fixed_components: SourceComponentMetadata,
        aggregate_components: Mapping[str, Sequence[SourceMetadataScalar]],
        plane_count: int,
    ) -> SourceImageProvenancePlanes:
        """Expand one explicitly ordered varying coordinate into runtime planes.

        Neither filenames, page counts, nor plate cardinalities establish this
        coordinate domain. The caller must supply its original declaration.
        """
        component_names = frozenset(AxisFamily.active().names())
        if not cls._is_complete_disjoint_component_domain(
            fixed_components, aggregate_components, component_names
        ):
            raise ValueError(
                "Image plane domain requires complete disjoint components."
            )
        if type(plane_count) is not int or plane_count <= 0:
            raise ValueError(
                "Image plane domain requires a positive integer plane count."
            )
        varying_component, declared_values = next(iter(aggregate_components.items()))
        if not isinstance(declared_values, Sequence) or isinstance(
            declared_values, str
        ):
            raise TypeError(
                "Image plane domain requires an ordered coordinate sequence."
            )
        values = tuple(declared_values)
        coordinates = (*fixed_components.values(), *values)
        if any(
            not isinstance(value, (str, int, float))
            or isinstance(value, bool)
            or (isinstance(value, str) and not value)
            or (isinstance(value, float) and not isfinite(value))
            for value in coordinates
        ):
            raise ValueError("Image plane coordinates must be finite nonempty scalars.")
        if not cls._has_unique_coordinate_values(values, plane_count):
            raise ValueError(
                "Image plane domain cardinality or unique ordering conflicts."
            )
        return cls.from_components(
            paths=(path,) * plane_count,
            component_metadata=tuple(
                {**fixed_components, varying_component: value} for value in values
            ),
        )

    @classmethod
    def from_contributor_components(
        cls,
        *,
        paths: SourceImageProvenancePlanePathValues = (),
        component_metadata: SourceImageProvenancePlaneMetadataValues = (),
    ) -> SourceImageProvenancePlanes:
        """Build non-projectable pixel contributors from scalar identities."""
        return cls(
            tuple(
                SourceImageProvenanceContributor(identity)
                for identity in cls._identities_from_components(
                    paths=paths,
                    component_metadata=component_metadata,
                )
            )
        )

    @classmethod
    def from_mapping(cls, values: Any) -> SourceImageProvenancePlanes:
        """Admit factored current wire or the historic flat persisted sequence."""
        identities: Sequence[Mapping[str, Any]] | None
        planes: Any
        if isinstance(values, Mapping):
            expected_keys = {declared.name for declared in fields(_FactoredProvenanceWire)}
            if set(values) != expected_keys:
                raise ValueError(
                    "Factored provenance requires exactly identities and planes."
                )
            wire = _FactoredProvenanceWire(
                identities=values["identities"],
                planes=values["planes"],
            )
            identities = wire.identities
            planes = wire.planes
            if not isinstance(identities, Sequence) or isinstance(
                identities, (str, bytes, bytearray)
            ):
                raise TypeError("Source provenance identities must be a sequence.")
            # Validate even unreferenced facts; references never weaken admission.
            for facts in identities:
                SourceImageIdentity.from_mapping(facts)
        else:
            identities = None
            planes = values
        if not isinstance(planes, Sequence) or isinstance(planes, (str, bytes, bytearray)):
            raise TypeError("Source provenance planes must be a sequence.")
        return cls(
            tuple(
                SourceImageProvenancePlane.from_mapping(item, identities)
                for item in planes
            )
        )

    def to_mapping(self) -> dict[str, object]:
        """Snapshot current identity facts once locally, retaining ordered aliases.

        The mutable birth fingerprint is intentionally not a wire grouping key.
        Full current JSON facts decide equality only within this serialization.
        """
        object_indices: dict[int, int] = {}
        fact_indices: dict[str, int] = {}
        identities: list[dict[str, object]] = []

        def record(plane: SourceImageProvenancePlane) -> dict[str, object]:
            identity = plane.source_identity
            marker = id(identity)
            if marker not in object_indices:
                facts: dict[str, object] = {
                    "path": identity.path,
                    "component_metadata": to_jsonable(identity.component_metadata),
                }
                canonical = json.dumps(facts, sort_keys=True, separators=(",", ":"))
                if canonical not in fact_indices:
                    fact_indices[canonical] = len(identities)
                    identities.append(facts)
                object_indices[marker] = fact_indices[canonical]
            return {
                "identity": object_indices[marker],
                "identity_kind": plane.identity_kind,
                "source_image_name": plane.source_image_name,
                "contributors": [record(item) for item in plane.contributors],
            }

        return {
            "identities": identities,
            "planes": [record(plane) for plane in self.planes],
        }

    @property
    def paths(self) -> SourceImageProvenancePlanePathValues:
        return self._paths

    @property
    def component_metadata(self) -> SourceImageProvenancePlaneMetadataValues:
        return self._component_metadata

    @property
    def runtime_component_metadata(
        self,
    ) -> SourceImageProvenancePlaneMetadataValues:
        """Return component metadata for projectable runtime planes only."""
        return tuple(
            plane.source_identity.component_metadata for plane in self._runtime_planes
        )

    @property
    def count(self) -> int:
        """Return projectable runtime-plane cardinality."""
        return len(self._runtime_planes)

    @property
    def identity_count(self) -> int:
        """Return all top-level provenance identities, including contributors."""
        return len(self.planes)

    @property
    def contributors(self) -> tuple[SourceImageProvenanceContributor, ...]:
        """Return all direct and runtime-plane-nested pixel contributors."""
        return tuple(
            contributor
            for plane in self.planes
            for contributor in (plane.handle_contributors())
        )

    @property
    def contributor_groups(
        self,
    ) -> tuple[tuple[SourceImageProvenanceContributor, ...], ...]:
        """Contributors grouped by the pixels they reduce into: top-level ones
        into the whole payload, nested ones into their own runtime plane."""
        return (
            tuple(
                plane
                for plane in self.planes
                if isinstance(plane, SourceImageProvenanceContributor)
            ),
            *(
                plane.contributors
                for plane in self.planes
                if not isinstance(plane, SourceImageProvenanceContributor)
            ),
        )

    @property
    def represented_source_image_names(self) -> tuple[str, ...]:
        """Return every alias owned by a runtime plane or pixel contributor."""

        return tuple(
            dict.fromkeys(
                name
                for plane in self.planes
                for name in plane.represented_source_image_names
            )
        )

    @property
    def runtime_source_image_names(self) -> tuple[str, ...]:
        """Return the complete alias axis for projectable runtime planes."""

        names = tuple(plane.source_image_name for plane in self._runtime_planes)
        if not names or any(name is None for name in names):
            return ()
        return tuple(name for name in names if name is not None)

    @property
    def contributor_count(self) -> int:
        return len(self.contributors)

    @property
    def plane_count_sources(self) -> tuple[int, ...]:
        path_count = len(self.paths)
        component_metadata_count = len(self.component_metadata)
        return tuple(
            count for count in (path_count, component_metadata_count) if count > 0
        )

    def names_every_path(self) -> bool:
        """Whether there are source planes and each has a known path."""
        return self.has_values and all(path is not None for path in self.paths)

    @property
    def has_values(self) -> bool:
        return bool(self.planes)

    @property
    def identity(self) -> tuple[SourceImageProvenancePlaneIdentity, ...]:
        return self._identity

    def plane(self, index: int) -> SourceImageProvenancePlane:
        if 0 <= index < len(self._runtime_planes):
            return self._runtime_planes[index]
        return RuntimeSourceImageProvenancePlane()

    def select(self, indices: Sequence[int]) -> SourceImageProvenancePlanes:
        """Return provenance planes selected by source-plane index."""
        return type(self)(tuple(self.plane(int(index)) for index in indices))

    def as_contributors(
        self,
        source_image_names: Sequence[str] = (),
    ) -> SourceImageProvenancePlanes:
        """Reclassify removed runtime planes as non-projectable contributors."""
        names = tuple(str(name) for name in source_image_names)
        contributors: list[SourceImageProvenanceContributor] = []
        runtime_index = 0
        for plane in self.planes:
            runtime_index = plane.handle_as_contributors(
                contributors, runtime_index, names
            )
        unique_contributors: list[SourceImageProvenanceContributor] = []
        named_addresses: dict[
            tuple[str, str | None], list[SourceImageProvenanceContributor]
        ] = {}
        for contributor in contributors:
            # A derived image and its original can name the same source at this
            # runtime slice. Removed axes represent source identities, not the
            # number of routes through which those sources contributed pixels.
            # Read current addresses; the identity snapshot can predate edits.
            address = contributor.named_address_key()
            if address is not None:
                same_address = named_addresses.setdefault(address, [])
                if any(
                    existing.source_identity.component_metadata
                    == contributor.source_identity.component_metadata
                    for existing in same_address
                ):
                    continue
                same_address.append(contributor)
            unique_contributors.append(contributor)
        return type(self)(tuple(unique_contributors))

    def with_missing_from(
        self,
        fallback: Self,
    ) -> Self:
        if not self.planes:
            return fallback
        if not fallback.planes or len(self.planes) != len(fallback.planes):
            return self
        return type(self)(
            tuple(
                plane.with_missing_from(fallback_plane)
                for plane, fallback_plane in zip(self.planes, fallback.planes)
            )
        )
