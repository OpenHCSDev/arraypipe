"""Declaration hooks and cached normalized views for MeasurementDialect."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import ClassVar

from arraypipe.measurements.measurement_declarations import (
    MeasurementScope,
    RuntimeMeasurementFeatureSemanticMarker,
)
from arraypipe.measurements.measurement_row_qualifiers import (
    DEFAULT_MEASUREMENT_ROW_QUALIFIERS,
    RuntimeMeasurementRowQualifier,
)
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier

FeatureParts = tuple[str, ...]


def _parts(prefix: Iterable[str]) -> FeatureParts:
    return tuple(part for part in prefix if part)


def _unique_parts(prefixes: Iterable[Iterable[str]]) -> tuple[FeatureParts, ...]:
    return tuple(dict.fromkeys(_parts(prefix) for prefix in prefixes))


def _normalized_feature_families(
    families: Iterable[Iterable[str]],
) -> tuple[FeatureParts, ...]:
    return tuple(
        dict.fromkeys(
            tuple(
                part
                for part in normalize_runtime_identifier("_".join(family)).split("_")
                if part
            )
            for family in families
            if tuple(family)
        )
    )


class MeasurementDialectDeclarationsMixin(ABC):
    """Overridable declaration hooks and cached normalized views for MeasurementDialect."""

    row_qualifiers: ClassVar[tuple[RuntimeMeasurementRowQualifier, ...]] = (
        DEFAULT_MEASUREMENT_ROW_QUALIFIERS
    )

    @abstractmethod
    def _cached(self, name: str, compute: Callable[[], object]):
        """Memoize one derived declaration view until registries change."""

    # -- abstract declaration hooks (implemented with defaults on MeasurementDialect) --

    @abstractmethod
    def category_prefix_declarations(self) -> Iterable[FeatureParts]:
        """Measurement categories stripped before feature lookup."""

    @abstractmethod
    def feature_part_alias_declarations(self) -> Mapping[FeatureParts, FeatureParts]:
        """Direct feature-part rewrites."""

    @abstractmethod
    def alternative_feature_part_alias_declarations(
        self,
    ) -> Mapping[FeatureParts, tuple[FeatureParts, ...]]:
        """Ordered fallback fields for one feature."""

    @abstractmethod
    def source_qualified_feature_family_declarations(self) -> Iterable[FeatureParts]:
        """Feature families whose names end in a source-image name."""

    @abstractmethod
    def source_feature_prefix_declarations(self) -> Iterable[FeatureParts]: ...

    @abstractmethod
    def calculated_feature_prefix_declarations(self) -> Iterable[FeatureParts]: ...

    @abstractmethod
    def directional_pair_feature_alias_declarations(
        self,
    ) -> Mapping[str, tuple[str, int]]: ...

    @abstractmethod
    def scale_qualified_feature_prefix_declarations(self) -> Iterable[FeatureParts]: ...

    @abstractmethod
    def pair_correlation_feature_name_declaration(self) -> str | None: ...

    @abstractmethod
    def undirected_pair_feature_name_declarations(self) -> Iterable[str]: ...

    @abstractmethod
    def numbered_feature_prefix_alias_declarations(
        self,
    ) -> Mapping[str, tuple[str, ...]]: ...

    @abstractmethod
    def non_measurement_field_prefix_declarations(self) -> Iterable[str]:
        """Prefixes of structural row fields that are not measurements."""

    @abstractmethod
    def measurement_feature_marker_declarations(
        self,
        key: object,
    ) -> Iterable[type[RuntimeMeasurementFeatureSemanticMarker]]: ...

    def indexed_descriptor_suffix_width(
        self, feature_parts: FeatureParts
    ) -> int | None:
        """Trailing descriptor-index token width of one feature, if indexed."""
        del feature_parts
        return None

    def scope_name(self, scope: MeasurementScope) -> str:
        """Spelling of a measurement scope in this dialect."""
        return scope.value

    @abstractmethod
    def row_field_name(self, field_name: str) -> str:
        """Spelling of one written row field in this dialect."""

    @abstractmethod
    def render_spatial_grid_feature(
        self,
        grid_name: str,
        normalized_grid_name: str,
        normalized_field_name: str,
    ) -> str: ...

    # -- normalized views ------------------------------------------------------

    def row_field_names(self, field_names: Iterable[str]) -> tuple[str, ...]:
        return tuple(self.row_field_name(field_name) for field_name in field_names)

    def category_prefixes(self) -> tuple[FeatureParts, ...]:
        return self._cached(
            "category_prefixes",
            lambda: _unique_parts(self.category_prefix_declarations()),
        )

    def feature_part_aliases(self) -> Mapping[FeatureParts, FeatureParts]:
        return self._cached(
            "feature_part_aliases",
            lambda: MappingProxyType(
                {
                    _parts(parts): _parts(alias)
                    for parts, alias in self.feature_part_alias_declarations().items()
                }
            ),
        )

    def alternative_feature_part_aliases(
        self,
    ) -> Mapping[FeatureParts, tuple[FeatureParts, ...]]:
        return self._cached(
            "alternative_feature_part_aliases",
            lambda: MappingProxyType(
                {
                    _parts(parts): tuple(
                        _parts(alias) for alias in aliases if tuple(alias)
                    )
                    for parts, aliases in (
                        self.alternative_feature_part_alias_declarations().items()
                    )
                }
            ),
        )

    def source_qualified_feature_families(self) -> tuple[FeatureParts, ...]:
        return self._cached(
            "source_qualified_feature_families",
            lambda: _normalized_feature_families(
                self.source_qualified_feature_family_declarations()
            ),
        )

    def source_feature_prefixes(self) -> tuple[FeatureParts, ...]:
        return self._cached(
            "source_feature_prefixes",
            lambda: _unique_parts(self.source_feature_prefix_declarations()),
        )

    def calculated_feature_prefixes(self) -> tuple[FeatureParts, ...]:
        return self._cached(
            "calculated_feature_prefixes",
            lambda: _unique_parts(self.calculated_feature_prefix_declarations()),
        )

    def scale_qualified_feature_prefixes(self) -> tuple[FeatureParts, ...]:
        return self._cached(
            "scale_qualified_feature_prefixes",
            lambda: _unique_parts(self.scale_qualified_feature_prefix_declarations()),
        )

    def directional_pair_feature_aliases(self) -> Mapping[str, tuple[str, int]]:
        return self._cached(
            "directional_pair_feature_aliases",
            lambda: MappingProxyType(
                {
                    str(name): (str(alias[0]), int(alias[1]))
                    for name, alias in (
                        self.directional_pair_feature_alias_declarations().items()
                    )
                }
            ),
        )

    def numbered_feature_prefix_aliases(self) -> Mapping[str, tuple[str, ...]]:
        return self._cached(
            "numbered_feature_prefix_aliases",
            lambda: MappingProxyType(
                {
                    normalize_runtime_identifier(prefix): tuple(
                        normalize_runtime_identifier(part)
                        for part in alias
                        if str(part).strip()
                    )
                    for prefix, alias in (
                        self.numbered_feature_prefix_alias_declarations().items()
                    )
                    if str(prefix).strip()
                }
            ),
        )

    def pair_correlation_feature_name(self) -> str | None:
        value = self.pair_correlation_feature_name_declaration()
        return None if value is None else normalize_runtime_identifier(value)

    def undirected_pair_feature_names(self) -> frozenset[str]:
        return self._cached(
            "undirected_pair_feature_names",
            lambda: frozenset(
                normalize_runtime_identifier(name)
                for name in self.undirected_pair_feature_name_declarations()
            ),
        )

    @property
    def non_measurement_field_prefixes(self) -> tuple[str, ...]:
        """Normalized structural-field prefixes declared by the dialect."""
        return self._cached(
            "non_measurement_field_prefixes",
            lambda: tuple(
                normalize_runtime_identifier(prefix).rstrip("_") + "_"
                for prefix in self.non_measurement_field_prefix_declarations()
                if str(prefix).strip()
            ),
        )

    def measurement_feature_marker_types(
        self,
        key: object,
    ) -> tuple[type[RuntimeMeasurementFeatureSemanticMarker], ...]:
        """Producer-declared semantic marker types for one feature key."""
        marker_types = tuple(self.measurement_feature_marker_declarations(key))
        for marker_type in marker_types:
            if not isinstance(marker_type, type) or not issubclass(
                marker_type,
                RuntimeMeasurementFeatureSemanticMarker,
            ):
                raise TypeError(
                    f"{type(self).__name__}.measurement_feature_marker_declarations "
                    "must return RuntimeMeasurementFeatureSemanticMarker types."
                )
        return marker_types

    def spatial_grid_measurement_feature_name(
        self,
        grid_name: str,
        field_name: str,
    ) -> str:
        """Render one canonical spatial-grid field in this dialect."""
        return self.render_spatial_grid_feature(
            grid_name,
            normalize_runtime_identifier(grid_name),
            normalize_runtime_identifier(field_name),
        )

    def row_qualifier_suffixes(
        self,
        row: Mapping[str, object],
        field_name: str,
    ) -> tuple[str, ...]:
        """Rendered qualifier suffixes a row contributes to one feature name."""
        field_parts = tuple(
            part for part in normalize_runtime_identifier(field_name).split("_") if part
        )
        return tuple(
            rendered
            for qualifier in self.row_qualifiers
            if qualifier.applies_to(field_parts)
            for rendered in (qualifier.render_row(row),)
            if rendered is not None
        )
