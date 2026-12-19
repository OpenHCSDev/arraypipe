"""Relationship-derived runtime measurement projection."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from arraypipe.equivalence.keys import RuntimeMeasurementFeatureKey
from arraypipe.measurements.measurement_dialect import (
    MeasurementDialect,
    MeasurementFeatureDialectFields,
)
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier
from metaclass_registry import RegistryFamily, RegistryKeyAttribute

from metaclass_registry.strategies import MostDerivedContextStrategyMixin
from arraypipe.measurements.measurement_declarations import MeasurementStatistic
from functools import lru_cache
from arraypipe.payload.runtime_identifier import (
    normalize_runtime_source_name,
    runtime_source_name_tokens,
)


_RuntimeMeasurementNameParts = tuple[tuple[str, ...], tuple[str, ...]]


_RuntimeSourceTokenGroups = tuple[tuple[str, tuple[str, ...]], ...]


_MEASUREMENT_AGGREGATE_PREFIXES = frozenset({MeasurementStatistic.MEAN.value})


@dataclass(frozen=True)
class RuntimeMeasurementNamePartsProjection:
    """Dialect-aware semantic projection for runtime measurement feature parts."""

    parts: tuple[str, ...]
    dialect: MeasurementDialect
    known_source_names: tuple[str, ...] = ()

    @classmethod
    def from_feature_name(
        cls,
        feature_name: str,
        dialect: MeasurementDialect,
        *,
        known_source_names: tuple[str, ...] = (),
    ) -> RuntimeMeasurementNamePartsProjection:
        return cls(
            normalized_measurement_feature_name_parts(feature_name),
            dialect,
            known_source_names,
        )

    def strip_category_prefix_for_core(self) -> RuntimeMeasurementNamePartsProjection:
        prefix = _core_strip_category_prefix_for_parts(
            self.parts,
            self.dialect,
        )
        if prefix:
            return RuntimeMeasurementNamePartsProjection(
                self.parts[len(prefix) :],
                self.dialect,
                self.known_source_names,
            )
        return self

    def source_qualifier_tokens(self) -> _RuntimeMeasurementNameParts:
        source_token_groups = _source_name_token_groups(self.known_source_names)
        stripped: list[str] = []
        source_names: list[str] = []
        index = 0
        while index < len(self.parts):
            matched_source_name = _matching_source_name_at(
                self.parts,
                index,
                source_token_groups,
            )
            if matched_source_name is not None:
                source_names.append(matched_source_name)
                index += len(matched_source_name.split("_"))
                continue
            if (
                index + 1 < len(self.parts)
                and self.parts[index] in self.dialect.source_qualifier_prefix_tokens
                and self.parts[index + 1] in self.dialect.source_qualifier_suffix_tokens
            ):
                source_names.append(f"{self.parts[index]}_{self.parts[index + 1]}")
                index += 2
                continue
            stripped.append(self.parts[index])
            index += 1
        return tuple(stripped), tuple(source_names)

    def semantic_core_parts(self) -> tuple[str, ...]:
        aliased = self.dialect.feature_part_aliases().get(self.parts)
        if aliased is not None:
            return aliased
        numbered_alias = _numbered_feature_parts_alias(self.parts, self.dialect)
        if numbered_alias is not None:
            return numbered_alias
        for prefix in self.dialect.scale_qualified_feature_prefixes():
            if (
                len(self.parts) == len(prefix) + 1
                and self.parts[: len(prefix)] == prefix
                and self.parts[-1].isdigit()
            ):
                return prefix
        if (
            len(self.parts) > 2
            and self.parts[:2] == ("threshold", "otsu")
            and all(
                part.isdigit() or part in self.dialect.threshold_qualifier_tokens
                for part in self.parts[2:]
            )
        ):
            return self.parts[:2]
        if len(self.parts) == 3 and self.parts[:2] == ("center", "mass"):
            return ("center", "mass", "intensity", self.parts[2])
        if (
            len(self.parts) == 2
            and self.parts[0] == "center"
            and self.parts[1] in {"x", "y", "z"}
        ):
            return ("center", self.parts[1])
        return self.parts

    def source_feature_name_and_source(self) -> tuple[str, str | None] | None:
        """Protect dialect-defined source feature phrases from source-name extraction."""
        for prefix in self.dialect.source_feature_prefixes():
            if self.parts[: len(prefix)] != prefix:
                continue
            source_parts = self.parts[len(prefix) :]
            source_name = "_".join(source_parts) if source_parts else None
            return "_".join(prefix), source_name
        return None

    @lru_cache(maxsize=65536)
    def semantic_feature_and_source(self) -> tuple[str, str | None]:
        """Project the semantic core of these dialect-bound feature parts."""
        aggregate = RuntimeAggregateFeatureIdentity.from_parts(self.parts, self.dialect)
        if aggregate is not None:
            feature_name, source_name = type(self).from_feature_name(
                aggregate.feature_name, self.dialect,
                known_source_names=self.known_source_names,
            ).semantic_feature_and_source()
            feature_parts = tuple(part for part in feature_name.split('_') if part)
            if feature_parts:
                return '_'.join((aggregate.aggregate, *aggregate.object_name_parts, *feature_parts)), source_name
        projection = self.strip_category_prefix_for_core()
        direct_alias = self.dialect.feature_part_aliases().get(projection.parts)
        if direct_alias is not None:
            return '_'.join(direct_alias), None
        source_feature = projection.source_feature_name_and_source()
        if source_feature is not None:
            return source_feature
        parts, source_names = projection.source_qualifier_tokens()
        core_parts = type(self)(parts, self.dialect, self.known_source_names).semantic_core_parts()
        return '_'.join(core_parts), '__'.join(source_names) if source_names else None


@dataclass(frozen=True)
class RuntimeAggregateFeatureIdentity:
    """Parsed aggregate measurement feature identity."""

    aggregate: str
    object_name_parts: tuple[str, ...]
    feature_parts: tuple[str, ...]

    @classmethod
    def from_parts(
        cls,
        parts: tuple[str, ...],
        dialect: MeasurementDialect,
    ) -> RuntimeAggregateFeatureIdentity | None:
        """Parse an aggregate feature using the runtime measurement dialect."""
        if len(parts) < 3 or parts[0] not in _MEASUREMENT_AGGREGATE_PREFIXES:
            return None
        object_name_parts, feature_parts = _aggregate_object_and_feature_parts(
            parts[1:],
            dialect,
        )
        if not object_name_parts or not feature_parts:
            return None
        return cls(
            aggregate=parts[0],
            object_name_parts=object_name_parts,
            feature_parts=feature_parts,
        )

    @classmethod
    def candidates_from_parts(
        cls,
        parts: tuple[str, ...],
    ) -> tuple[RuntimeAggregateFeatureIdentity, ...]:
        """Return all aggregate object/feature splits for family-owned suffixes."""
        if len(parts) < 3 or parts[0] not in _MEASUREMENT_AGGREGATE_PREFIXES:
            return ()
        return tuple(
            cls(
                aggregate=parts[0],
                object_name_parts=parts[1:feature_start_index],
                feature_parts=parts[feature_start_index:],
            )
            for feature_start_index in range(2, len(parts))
        )

    @property
    def object_name(self) -> str:
        return "_".join(self.object_name_parts)

    @property
    def feature_name(self) -> str:
        return "_".join(self.feature_parts)


def _measurement_qualifier_parts_only(parts: tuple[str, ...]) -> bool:
    return bool(parts) and all(part.isdigit() for part in parts)


@lru_cache(maxsize=65536)
def normalized_measurement_feature_name_parts(feature_name: str) -> tuple[str, ...]:
    """Return normalized runtime feature-name parts for semantic projection."""
    return tuple(
        part for part in normalize_runtime_identifier(feature_name).split("_") if part
    )


def _numbered_feature_parts_alias(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> tuple[str, ...] | None:
    if len(parts) != 2 or not parts[1].isdigit():
        return None
    prefix_alias = dialect.numbered_feature_prefix_aliases().get(parts[0])
    if prefix_alias is None:
        return None
    return (*prefix_alias, str(int(parts[1])))


@lru_cache(maxsize=1024)
def _source_name_token_groups(
    known_source_names: tuple[str, ...],
) -> _RuntimeSourceTokenGroups:
    groups = tuple(
        (normalized, runtime_source_name_tokens(normalized))
        for normalized in (
            normalize_runtime_source_name(source_name)
            for source_name in known_source_names
        )
        if normalized
    )
    return tuple(sorted(groups, key=lambda group: (-len(group[1]), group[0])))


def _matching_source_name_at(
    parts: tuple[str, ...],
    index: int,
    source_token_groups: _RuntimeSourceTokenGroups,
) -> str | None:
    for source_name, source_parts in source_token_groups:
        if parts[index : index + len(source_parts)] == source_parts:
            return source_name
    return None


def _aggregate_object_and_feature_parts(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> _RuntimeMeasurementNameParts:
    for index in range(1, len(parts)):
        if _starts_aggregate_feature_parts(parts[index:], dialect):
            return parts[:index], parts[index:]
    return parts[:1], parts[1:]


def _starts_aggregate_feature_parts(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> bool:
    return (
        _starts_with_measurement_category(parts, dialect)
        or parts in dialect.feature_part_aliases()
    )


def _starts_with_measurement_category(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> bool:
    return bool(
        _category_prefix_for_parts(
            parts,
            dialect,
        )
    )


@lru_cache(maxsize=16384)
def _category_prefix_for_parts(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> tuple[str, ...]:
    """Return the longest dialect-declared category prefix for ``parts``."""
    matches = tuple(
        prefix
        for prefix in dialect.category_prefixes()
        if len(parts) >= len(prefix) and parts[: len(prefix)] == prefix
    )
    if not matches:
        return ()
    return max(matches, key=len)


@lru_cache(maxsize=16384)
def _core_strip_category_prefix_for_parts(
    parts: tuple[str, ...],
    dialect: MeasurementDialect,
) -> tuple[str, ...]:
    """Return the longest category prefix stripped from core feature identity."""
    calculated_prefixes = frozenset(dialect.calculated_feature_prefixes())
    matching_prefixes = tuple(
        prefix
        for prefix in dialect.category_prefixes()
        if prefix not in calculated_prefixes
        and _should_strip_category_prefix(parts, prefix, dialect)
    )
    if not matching_prefixes:
        return ()
    return max(matching_prefixes, key=len)


def _should_strip_category_prefix(
    parts: tuple[str, ...],
    prefix: tuple[str, ...],
    dialect: MeasurementDialect,
) -> bool:
    if parts[: len(prefix)] != prefix or len(parts) <= len(prefix):
        return False
    suffix = parts[len(prefix) :]
    pair_correlation_feature_name = dialect.pair_correlation_feature_name()
    if pair_correlation_feature_name is not None and prefix == (
        pair_correlation_feature_name,
    ):
        return not _measurement_qualifier_parts_only(suffix)
    return True


@dataclass(frozen=True)
class RelationshipAggregateFeatureContext(MeasurementFeatureDialectFields):
    """Semantic context for deriving parent-row aggregates from child rows."""

    source_name: str
    target_name: str


class RelationshipAggregateFeatureSemantics(MostDerivedContextStrategyMixin[RelationshipAggregateFeatureContext]):
    """Map child measurement features onto relationship aggregate features."""

    __registry_family__ = RegistryFamily(RegistryKeyAttribute.STRATEGY_KEY)

    strategy_key: ClassVar[str | None] = None

    @abstractmethod
    def matches(self, context: RelationshipAggregateFeatureContext) -> bool:
        """Return whether this semantic strategy owns the feature context."""

    @abstractmethod
    def required_child_feature_names(
        self,
        context: RelationshipAggregateFeatureContext,
    ) -> tuple[str, ...]:
        """Return child-row features needed to synthesize the aggregate."""

    @abstractmethod
    def aggregate_feature_name(
        self,
        context: RelationshipAggregateFeatureContext,
        *,
        aggregate: str = MeasurementStatistic.MEAN.value,
    ) -> str:
        """Return the source-row aggregate feature emitted for a child feature."""

    def aggregate_child_feature_name(
        self,
        context: RelationshipAggregateFeatureContext,
    ) -> str:
        """Return the child feature semantically represented by ``context``."""
        return normalize_runtime_identifier(context.feature_name)

    @staticmethod
    def target_aggregate_feature_name(
        target_name: str,
        child_feature_name: str,
        *,
        aggregate: str = MeasurementStatistic.MEAN.value,
    ) -> str:
        parts = (
            normalize_runtime_identifier(aggregate),
            normalize_runtime_identifier(target_name),
            normalize_runtime_identifier(child_feature_name),
        )
        return "_".join(part for part in parts if part)

    @classmethod
    def aggregate_child_feature_name_from_key(
        cls,
        feature: RuntimeMeasurementFeatureKey,
        dialect: MeasurementDialect,
    ) -> str | None:
        """Return child feature represented by a relationship aggregate key."""
        aggregate_identity = RuntimeAggregateFeatureIdentity.from_parts(
            tuple(part for part in feature.feature_name.split("_") if part),
            dialect,
        )
        if aggregate_identity is None:
            return None
        context = RelationshipAggregateFeatureContext(
            source_name=feature.subject.name or "",
            target_name=aggregate_identity.object_name,
            feature_name=aggregate_identity.feature_name,
            dialect=dialect,
        )
        semantics = cls.for_context(context, required=False)
        if semantics is None:
            return None
        return semantics.aggregate_child_feature_name(context)


class GenericRelationshipAggregateFeatureSemantics(
    RelationshipAggregateFeatureSemantics
):
    """Default relationship aggregates preserve the child feature identity."""

    strategy_key = "generic"

    def matches(self, context: RelationshipAggregateFeatureContext) -> bool:
        del context
        return True

    def required_child_feature_names(
        self,
        context: RelationshipAggregateFeatureContext,
    ) -> tuple[str, ...]:
        return (normalize_runtime_identifier(context.feature_name),)

    def aggregate_feature_name(
        self,
        context: RelationshipAggregateFeatureContext,
        *,
        aggregate: str = MeasurementStatistic.MEAN.value,
    ) -> str:
        return self.target_aggregate_feature_name(
            context.target_name,
            context.feature_name,
            aggregate=aggregate,
        )
