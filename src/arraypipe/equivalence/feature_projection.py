"""Dialect-aware feature names and keys, with each naming mode owning its projection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing import ClassVar

from arraypipe.registry import KeyedAutoRegistry

from arraypipe.equivalence.keys import (
    RuntimeMeasurementFeatureKey,
    RuntimeMeasurementFeatureKeySourceContext,
    RuntimeMeasurementSourcePair,
    RuntimeMeasurementSubjectKey,
)
from arraypipe.equivalence.policy import RuntimeEquivalencePolicy, RuntimeMeasurementFeatureNameMode
from arraypipe.equivalence.relationships import (
    RuntimeAggregateFeatureIdentity,
    RuntimeMeasurementNamePartsProjection,
)
from arraypipe.measurements.measurement_declarations import MeasurementScope, MeasurementStatistic
from arraypipe.measurements.measurement_dialect import MeasurementFeatureDialectFields
from arraypipe.measurements.runtime_measurements import ObjectCoreMeasurementFeature
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier, normalize_runtime_source_name


@dataclass(frozen=True)
class RuntimeMeasurementNameProjection(
    MeasurementFeatureDialectFields,
    KeyedAutoRegistry,
    ABC,
    registry_key='mode',
):
    """A normalized field name under one declared equivalence naming mode."""

    mode: ClassVar[RuntimeMeasurementFeatureNameMode]
    known_source_names: tuple[str, ...] = ()
    source_name: str | None = field(default=None, kw_only=True)

    @classmethod
    def from_feature_name(
        cls,
        feature_name: str,
        policy: RuntimeEquivalencePolicy,
        source_name: str | None,
        known_source_names: tuple[str, ...],
    ) -> RuntimeMeasurementNameProjection:
        member = cls.named(policy.measurement_feature_name_mode)
        if member is None:
            raise ValueError(f'No measurement projection for {policy.measurement_feature_name_mode!r}')
        return member(
            feature_name=normalize_runtime_identifier(feature_name),
            dialect=policy.measurement_dialect,
            known_source_names=known_source_names,
            source_name=(None if source_name is None else normalize_runtime_source_name(source_name)),
        )

    @abstractmethod
    def project(self) -> tuple[str, str | None]:
        """Return the required feature and source identity for this naming mode."""


class FullMeasurementNameProjection(RuntimeMeasurementNameProjection):
    """Keep the complete normalized feature spelling and explicit source."""

    mode = RuntimeMeasurementFeatureNameMode.FULL

    def project(self) -> tuple[str, str | None]:
        return self.feature_name, self.source_name


class SemanticCoreMeasurementNameProjection(RuntimeMeasurementNameProjection):
    """Project dialect aliases, source qualifiers and directed source pairs."""

    mode = RuntimeMeasurementFeatureNameMode.SEMANTIC_CORE

    def project(self) -> tuple[str, str | None]:
        feature_name, field_source_name = RuntimeMeasurementNamePartsProjection.from_feature_name(
            self.feature_name,
            self.dialect,
            known_source_names=self.known_source_names,
        ).semantic_feature_and_source()
        source_name = field_source_name or self.source_name
        if source_name is None:
            return feature_name, None
        alias = self.dialect.directional_pair_feature_aliases().get(feature_name)
        if feature_name in self.dialect.undirected_pair_feature_names():
            pair = RuntimeMeasurementSourcePair.from_source_name(source_name)
            if pair is None:
                return feature_name, source_name
            return feature_name, RuntimeMeasurementSourcePair(*sorted((pair.first, pair.second))).source_name
        if alias is None:
            return feature_name, source_name
        pair = RuntimeMeasurementSourcePair.from_source_name(source_name)
        if pair is None:
            return feature_name, source_name
        canonical_feature_name, direction_index = alias
        directed_source_name = pair.reversed_source_name if direction_index == 2 else pair.source_name
        return canonical_feature_name, directed_source_name


class RuntimeMeasurementFeatureProjection(RuntimeMeasurementFeatureKeySourceContext):
    """The source context itself projects its qualified feature key."""

    def subject_feature_name(self, feature_name: str) -> str:
        return self.subject.for_subject_strip_subject_suffix_feature_name(feature_name)

    def key(self) -> RuntimeMeasurementFeatureKey | None:
        aggregate_key = self.aggregate_key()
        if aggregate_key is not None:
            return aggregate_key
        feature_name, source_name = RuntimeMeasurementNameProjection.from_feature_name(
            self.field_name, self.policy, self.source_name, self.known_source_names,
        ).project()
        if self.qualifiers:
            feature_name, source_name = RuntimeMeasurementNameProjection.from_feature_name(
                '_'.join((feature_name, *self.qualifiers)), self.policy,
                source_name, self.known_source_names,
            ).project()
        feature_name = self.subject_feature_name(feature_name)
        if not feature_name:
            return None
        return RuntimeMeasurementFeatureKey.from_source_qualified_feature(
            self.subject, feature_name, source_name, self.policy.measurement_dialect,
            qualifiers=self.qualifiers,
        )

    def aggregate_key(self) -> RuntimeMeasurementFeatureKey | None:
        if not self.subject.scope.accepts_aggregate_feature_key:
            return None
        parts = tuple(part for part in normalize_runtime_identifier(self.field_name).split('_') if part)
        if MeasurementStatistic.is_count_prefix(parts):
            return RuntimeMeasurementFeatureKey.from_subject_feature(
                RuntimeMeasurementSubjectKey(scope=MeasurementScope.OBJECT, name='_'.join(parts[1:])),
                ObjectCoreMeasurementFeature.OBJECT_COUNT.value,
                MeasurementStatistic.COUNT.value,
            )
        aggregate = RuntimeAggregateFeatureIdentity.from_parts(parts, self.policy.measurement_dialect)
        if aggregate is None:
            return None
        feature_name, source_name = RuntimeMeasurementNameProjection.from_feature_name(
            aggregate.feature_name, self.policy, None, self.known_source_names,
        ).project()
        return RuntimeMeasurementFeatureKey.from_source_qualified_feature(
            RuntimeMeasurementSubjectKey(scope=MeasurementScope.OBJECT, name=aggregate.object_name),
            feature_name, source_name, self.policy.measurement_dialect, aggregate.aggregate,
        )


class RuntimeLongFormMeasurementFeatureProjection(RuntimeMeasurementFeatureProjection):
    """Long-form fields already carry their feature identity without suffix stripping."""

    def subject_feature_name(self, feature_name: str) -> str:
        return feature_name
