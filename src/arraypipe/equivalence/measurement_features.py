"""Nominal feature-role semantics for runtime measurement equivalence."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

from arraypipe.equivalence.cells import (
    RuntimeCellSignature,
    RuntimeCellValueKind,
)
from arraypipe.equivalence.keys import RuntimeMeasurementFeatureKey
from arraypipe.equivalence.measurement_feature_semantics import RuntimeMeasurementFeatureSemanticProfile
from arraypipe.equivalence.policy import RuntimeEquivalencePolicy
from arraypipe.measurements.measurement_declarations import (
    MeasurementStatistic,
    ObjectLocationFeatureMarker,
)
from arraypipe.measurements.measurement_dialect import MeasurementDialect
from arraypipe.measurements.runtime_measurements import (
    ObjectCoreMeasurementFeature,
    ObjectShapeDescriptorFeatureMarker,
    RuntimeMeasurementFeature,
    RuntimeMeasurementFeatureRelation,
    RuntimeMeasurementFeatureSemanticMarker,
)
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier
from metaclass_registry import AutoRegisterMeta, RegistryFamily, RegistryKeyAttribute

from metaclass_registry.strategies import EnumKeyedStrategyMixin




@dataclass(frozen=True, slots=True)
class _SparseNumericInstability:
    """Policy fragment for sparse numeric runtime-equivalence instability."""

    abs_tolerance: float
    rel_tolerance: float
    max_unstable_values: int
    max_unstable_fraction: float

    @classmethod
    def from_values(
        cls,
        abs_tolerance: float,
        rel_tolerance: float,
        max_unstable_values: int,
        max_unstable_fraction: float,
    ) -> _SparseNumericInstability:
        return cls(
            abs_tolerance=abs_tolerance,
            rel_tolerance=rel_tolerance,
            max_unstable_values=max_unstable_values,
            max_unstable_fraction=max_unstable_fraction,
        )

    def unstable_cap(self, stable_value_count: int) -> int:
        return max(
            self.max_unstable_values,
            math.ceil(stable_value_count * self.max_unstable_fraction),
        )

    def relaxed_policy(
        self,
        base_policy: RuntimeEquivalencePolicy,
    ) -> RuntimeEquivalencePolicy:
        return RuntimeEquivalencePolicy(
            numeric_decimal_places=base_policy.numeric_decimal_places,
            numeric_abs_tolerance=self.abs_tolerance,
            numeric_rel_tolerance=self.rel_tolerance,
            measurement_feature_name_mode=base_policy.measurement_feature_name_mode,
        )

def runtime_cell_signature_counters_equivalent(
    reference: Counter[RuntimeCellSignature],
    candidate: Counter[RuntimeCellSignature],
    policy: RuntimeEquivalencePolicy,
) -> bool:
    """Return whether two canonical cell multisets are equivalent."""
    if reference == candidate:
        return True
    if policy.numeric_abs_tolerance == 0 and policy.numeric_rel_tolerance == 0:
        return False

    reference_exact, reference_numbers = split_approximate_numeric_signatures(reference)
    candidate_exact, candidate_numbers = split_approximate_numeric_signatures(candidate)
    return reference_exact == candidate_exact and finite_numeric_values_equivalent(
        reference_numbers,
        candidate_numbers,
        policy,
    )

def sparse_numeric_counters_equivalent(
    reference: Counter[RuntimeCellSignature],
    candidate: Counter[RuntimeCellSignature],
    policy: RuntimeEquivalencePolicy,
    *,
    abs_tolerance: float,
    rel_tolerance: float,
    max_unstable_values: int,
    max_unstable_fraction: float,
) -> bool:
    """Return whether sparse numeric instability is within policy bounds."""
    instability = _SparseNumericInstability.from_values(
        abs_tolerance,
        rel_tolerance,
        max_unstable_values,
        max_unstable_fraction,
    )
    reference_exact, reference_numbers = split_approximate_numeric_signatures(reference)
    candidate_exact, candidate_numbers = split_approximate_numeric_signatures(candidate)
    if not _sparse_nonfinite_numeric_counters_equivalent(
        reference_exact,
        candidate_exact,
        instability=instability,
    ):
        return False
    return sparse_numeric_values_equivalent(
        reference_numbers,
        candidate_numbers,
        policy,
        instability=instability,
    )

def split_approximate_numeric_signatures(
    signatures: Counter[RuntimeCellSignature],
) -> tuple[Counter[RuntimeCellSignature], tuple[float, ...]]:
    """Split exact non-finite/text signatures from finite numeric values."""
    exact: Counter[RuntimeCellSignature] = Counter()
    numbers: list[float] = []
    for signature, count in signatures.items():
        numeric = finite_signature_number(signature)
        if numeric is None:
            exact[signature] = count
            continue
        numbers.extend([numeric] * count)
    return exact, tuple(numbers)

def finite_signature_number(signature: RuntimeCellSignature) -> float | None:
    """Return a finite numeric value carried by a cell signature."""
    if signature.kind is not RuntimeCellValueKind.NUMBER:
        return None
    try:
        numeric = float(signature.value)
    except ValueError:
        return None
    return numeric if math.isfinite(numeric) else None

def finite_numeric_values_equivalent(
    reference: tuple[float, ...],
    candidate: tuple[float, ...],
    policy: RuntimeEquivalencePolicy,
) -> bool:
    """Return whether finite numeric values can be one-to-one tolerance matched."""
    if len(reference) != len(candidate):
        return False
    unmatched_reference, unmatched_candidate = unmatched_numeric_values(
        reference,
        candidate,
        policy,
    )
    return not unmatched_reference and not unmatched_candidate

def sparse_numeric_values_equivalent(
    reference_numbers: tuple[float, ...],
    candidate_numbers: tuple[float, ...],
    policy: RuntimeEquivalencePolicy,
    *,
    instability: _SparseNumericInstability,
) -> bool:
    """Return whether sparse finite numeric differences fit instability bounds."""
    unstable_cap = instability.unstable_cap(len(reference_numbers))
    unstable_policy = instability.relaxed_policy(policy)
    unmatched_reference, unmatched_candidate = unmatched_numeric_values(
        reference_numbers,
        candidate_numbers,
        policy,
    )
    relaxed_unmatched_reference, relaxed_unmatched_candidate = unmatched_numeric_values(
        unmatched_reference,
        unmatched_candidate,
        unstable_policy,
    )
    return (
        max(len(relaxed_unmatched_reference), len(relaxed_unmatched_candidate))
        <= unstable_cap
    )

def unmatched_numeric_values(
    reference: tuple[float, ...],
    candidate: tuple[float, ...],
    policy: RuntimeEquivalencePolicy,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return numeric values left after stable one-to-one tolerance matching."""
    reference_values = sorted(reference)
    candidate_values = sorted(candidate)
    unmatched_reference: list[float] = []
    unmatched_candidate: list[float] = []
    reference_index = 0
    candidate_index = 0
    while reference_index < len(reference_values) and candidate_index < len(
        candidate_values
    ):
        reference_value = reference_values[reference_index]
        candidate_value = candidate_values[candidate_index]
        if numbers_equivalent(reference_value, candidate_value, policy):
            reference_index += 1
            candidate_index += 1
            continue
        tolerance = max(
            policy.numeric_abs_tolerance,
            policy.numeric_rel_tolerance
            * max(abs(reference_value), abs(candidate_value)),
        )
        if candidate_value < reference_value - tolerance:
            unmatched_candidate.append(candidate_value)
            candidate_index += 1
            continue
        unmatched_reference.append(reference_value)
        reference_index += 1

    unmatched_reference.extend(reference_values[reference_index:])
    unmatched_candidate.extend(candidate_values[candidate_index:])
    return tuple(unmatched_reference), tuple(unmatched_candidate)

def numbers_equivalent(
    reference: float,
    candidate: float,
    policy: RuntimeEquivalencePolicy,
) -> bool:
    """Return whether two scalar numbers are within policy tolerance."""
    tolerance = max(
        policy.numeric_abs_tolerance,
        policy.numeric_rel_tolerance * max(abs(reference), abs(candidate)),
    )
    return abs(reference - candidate) <= tolerance

def _sparse_nonfinite_numeric_counters_equivalent(
    reference: Counter[RuntimeCellSignature],
    candidate: Counter[RuntimeCellSignature],
    *,
    instability: _SparseNumericInstability,
) -> bool:
    if reference == candidate:
        return True
    if any(not _signature_is_nonfinite_number(signature) for signature in reference):
        return False
    if any(not _signature_is_nonfinite_number(signature) for signature in candidate):
        return False

    unstable_cap = instability.unstable_cap(sum(reference.values()))
    missing = sum((reference - candidate).values())
    extra = sum((candidate - reference).values())
    return max(missing, extra) <= unstable_cap

def _signature_is_nonfinite_number(signature: RuntimeCellSignature) -> bool:
    if signature.kind is not RuntimeCellValueKind.NUMBER:
        return False
    try:
        numeric = float(signature.value)
    except ValueError:
        return False
    return not math.isfinite(numeric)



class SparseNumericCounterToleranceProfile(ABC, metaclass=AutoRegisterMeta):
    """Registered sparse numeric comparison tolerance profile."""

    __registry_family__ = RegistryFamily(RegistryKeyAttribute.STRATEGY_LABEL)
    __registry_key__ = "profile_key"
    __skip_if_no_key__ = True

    profile_key: ClassVar[str | None] = None

    @classmethod
    def profile_type(
        cls, profile_key: str
    ) -> type[SparseNumericCounterToleranceProfile]:
        """Return the registered sparse numeric profile for ``profile_key``."""
        try:
            return cls.__registry__[profile_key]
        except KeyError as exc:
            registered = tuple(cls.__registry__)
            raise ValueError(
                f"Unknown sparse numeric tolerance profile {profile_key!r}; "
                f"registered profiles: {registered!r}."
            ) from exc

    @classmethod
    def profile_type_for_descriptor(
        cls,
        descriptor: object,
    ) -> type[SparseNumericCounterToleranceProfile]:
        """Return the registered sparse numeric profile that owns ``descriptor``."""
        matches = tuple(
            profile_type
            for profile_type in cls.__registry__.values()
            if profile_type.matches_descriptor(descriptor)
        )
        if len(matches) != 1:
            names = tuple(profile_type.__name__ for profile_type in matches)
            raise ValueError(
                "Sparse numeric descriptor tolerance requires exactly one "
                f"matching profile for {descriptor!r}, got {names!r}."
            )
        return matches[0]

    @classmethod
    def matches_descriptor(cls, descriptor: object) -> bool:
        """Return whether this profile owns sparse tolerance for ``descriptor``."""
        del descriptor
        return False

    @classmethod
    def equivalent(
        cls,
        reference_values: Counter[RuntimeCellSignature],
        candidate_values: Counter[RuntimeCellSignature],
        policy: RuntimeEquivalencePolicy,
        *,
        descriptor: object | None = None,
    ) -> bool:
        """Return whether sparse numeric counters match under this profile."""
        tolerance = cls().tolerance(policy, descriptor=descriptor)
        return sparse_numeric_counters_equivalent(
            reference_values,
            candidate_values,
            policy,
            abs_tolerance=tolerance[0],
            rel_tolerance=tolerance[1],
            max_unstable_values=tolerance[2],
            max_unstable_fraction=tolerance[3],
        )

    @abstractmethod
    def tolerance(
        self,
        policy: RuntimeEquivalencePolicy,
        *,
        descriptor: object | None,
    ) -> tuple[float, float, int, float]:
        """Return sparse numeric tolerance settings."""

class ObjectBoundarySparseNumericTolerance(SparseNumericCounterToleranceProfile):
    """Object-boundary sparse jitter tolerance."""

    profile_key = "object_boundary"

    def tolerance(
        self,
        policy: RuntimeEquivalencePolicy,
        *,
        descriptor: object | None,
    ) -> tuple[float, float, int, float]:
        del descriptor
        return (
            policy.object_boundary_jitter_abs_tolerance,
            policy.object_boundary_jitter_rel_tolerance,
            policy.object_boundary_jitter_max_unstable_values,
            policy.object_boundary_jitter_max_unstable_fraction,
        )

class ShapeDescriptorSparseNumericTolerance(SparseNumericCounterToleranceProfile):
    """Shape-descriptor sparse tolerance."""

    profile_key = "shape_descriptor"

    def tolerance(
        self,
        policy: RuntimeEquivalencePolicy,
        *,
        descriptor: object | None,
    ) -> tuple[float, float, int, float]:
        del descriptor
        return (
            policy.shape_descriptor_abs_tolerance,
            policy.shape_descriptor_rel_tolerance,
            policy.shape_descriptor_max_unstable_values,
            policy.shape_descriptor_max_unstable_fraction,
        )

class BinarySparseNumericTolerance(SparseNumericCounterToleranceProfile):
    """Binary numeric sparse tolerance."""

    profile_key = "binary_numeric"

    def tolerance(
        self,
        policy: RuntimeEquivalencePolicy,
        *,
        descriptor: object | None,
    ) -> tuple[float, float, int, float]:
        del descriptor
        return (
            policy.numeric_abs_tolerance,
            policy.numeric_rel_tolerance,
            policy.object_boundary_jitter_max_unstable_values,
            policy.object_boundary_jitter_max_unstable_fraction,
        )


RuntimeMeasurementFactCounterMapping = Mapping[
    RuntimeMeasurementFeatureKey,
    Counter[RuntimeCellSignature],
]


@dataclass(frozen=True)
class TieSensitiveLocationValueFeatureRelation(RuntimeMeasurementFeatureRelation):
    """Location-feature relation gated by a stable value feature."""

    target_feature: RuntimeMeasurementFeature
    source_marker: type[RuntimeMeasurementFeatureSemanticMarker]
    target_marker: type[RuntimeMeasurementFeatureSemanticMarker]

    def __post_init__(self) -> None:
        if not self.target_marker.matches_feature(self.target_feature):
            raise ValueError(
                f"{self.target_feature!r} must carry {self.target_marker.__name__}."
            )

    def source_family_names(
        self,
        source_feature: RuntimeMeasurementFeature,
    ) -> tuple[str, ...]:
        """Return bare and marker-qualified source-family names."""
        if not self.source_marker.matches_feature(source_feature):
            raise ValueError(
                f"{source_feature!r} must carry {self.source_marker.__name__}."
            )
        return (
            source_feature.feature_family(),
            self.source_marker.qualified_family(source_feature),
        )

    def target_family_name(
        self,
        source_feature: RuntimeMeasurementFeature,
        source_family_name: str,
        feature_type: type[RuntimeMeasurementFeature],
    ) -> str | None:
        """Return the matching bare or marker-qualified target family."""
        del feature_type
        normalized_source_family = normalize_runtime_identifier(source_family_name)
        if normalized_source_family == source_feature.feature_family():
            return self.target_feature.feature_family()
        if normalized_source_family == self.source_marker.qualified_family(
            source_feature
        ):
            return self.target_marker.qualified_family(self.target_feature)
        return None


def object_measurement_feature_matches_marker(
    key: RuntimeMeasurementFeatureKey,
    marker_type: type[RuntimeMeasurementFeatureSemanticMarker],
    policy: RuntimeEquivalencePolicy,
) -> bool:
    """Return whether a runtime measurement key carries ``marker_type`` semantics."""
    if not issubclass(marker_type, RuntimeMeasurementFeatureSemanticMarker):
        raise TypeError(
            "marker_type must inherit RuntimeMeasurementFeatureSemanticMarker."
        )
    return _object_measurement_feature_matches_marker_cached(
        key.to_cache_payload(),
        marker_type,
        policy.measurement_dialect,
    )


@lru_cache(maxsize=65536)
def _object_measurement_feature_matches_marker_cached(
    key_payload: object,
    marker_type: type[RuntimeMeasurementFeatureSemanticMarker],
    dialect: MeasurementDialect,
) -> bool:
    key = RuntimeMeasurementFeatureKey.from_cache_payload(key_payload)
    policy = RuntimeEquivalencePolicy(
        measurement_dialect=dialect
    )
    provider_marker_types = policy.measurement_dialect.measurement_feature_marker_types(
        key
    )
    if any(
        issubclass(provider_marker_type, marker_type)
        for provider_marker_type in provider_marker_types
    ):
        return True
    profile = RuntimeMeasurementFeatureSemanticProfile.for_feature_key(key, policy)
    return profile.matches_marker(marker_type, policy)


@dataclass(frozen=True)
class FeatureReferenceMixin:
    """Shared feature, reference, candidate declarations."""

    feature: RuntimeMeasurementFeatureKey
    reference: RuntimeMeasurementFactCounterMapping
    candidate: RuntimeMeasurementFactCounterMapping
    policy: RuntimeEquivalencePolicy


@dataclass(frozen=True)
class SparseObjectBoundaryEquivalence(FeatureReferenceMixin):
    """Sparse object-boundary equivalence for object measurement features."""

    def values_equivalent(self) -> bool:
        if not self.policy.allow_sparse_object_boundary_jitter:
            return False
        if not self.feature.subject.scope.is_object:
            return False
        if self.feature.statistic not in MeasurementStatistic._value2member_map_:
            return False
        statistic = MeasurementStatistic(self.feature.statistic)
        return SparseObjectBoundaryStatisticEquivalence.for_enum_member(
            statistic
        ).values_equivalent(self)

    def boundary_numeric_counters_equivalent(self) -> bool:
        return ObjectBoundarySparseNumericTolerance.equivalent(
            self.reference[self.feature],
            self.candidate[self.feature],
            self.policy,
        )

    def shape_descriptor_values_equivalent(self) -> bool:
        if _numeric_counters_are_binary(
            self.reference[self.feature],
            self.candidate[self.feature],
        ):
            return BinarySparseNumericTolerance.equivalent(
                self.reference[self.feature],
                self.candidate[self.feature],
                self.policy,
            )
        return self.boundary_numeric_counters_equivalent()

    def identifier_counters_equivalent(
        self,
        reference: Counter[RuntimeCellSignature],
        candidate: Counter[RuntimeCellSignature],
    ) -> bool:
        if reference == candidate:
            return True
        if any(
            signature.kind is not RuntimeCellValueKind.NUMBER for signature in reference
        ):
            return False
        if any(
            signature.kind is not RuntimeCellValueKind.NUMBER for signature in candidate
        ):
            return False

        unstable_cap = max(
            self.policy.object_boundary_jitter_max_unstable_values,
            math.ceil(
                sum(reference.values())
                * self.policy.object_boundary_jitter_max_unstable_fraction
            ),
        )
        missing = sum((reference - candidate).values())
        extra = sum((candidate - reference).values())
        return max(missing, extra) <= unstable_cap


class SparseObjectBoundaryStatisticEquivalence(
    EnumKeyedStrategyMixin[MeasurementStatistic],
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Statistic-specific sparse object-boundary equivalence."""

    __registry_family__ = RegistryFamily(RegistryKeyAttribute.STRATEGY_LABEL)
    __enum_member_attr__ = "statistic"

    statistic: ClassVar[MeasurementStatistic]

    @abstractmethod
    def values_equivalent(
        self,
        context: SparseObjectBoundaryEquivalence,
    ) -> bool:
        """Return whether the statistic-specific sparse boundary values match."""


@dataclass(frozen=True)
class MeasurementFeatureStabilityPolicy(FeatureReferenceMixin):
    """Evaluate supporting measurement stability for feature equivalence."""

    def object_count_values_stable(self) -> bool:
        count_feature = RuntimeMeasurementFeatureKey(
            subject=self.feature.subject,
            feature_name=ObjectCoreMeasurementFeature.OBJECT_COUNT.value,
            statistic=MeasurementStatistic.COUNT.value,
        )
        shared_keys = self.reference.keys() & self.candidate.keys()
        if count_feature not in shared_keys:
            return self.feature in shared_keys and sum(
                self.reference[self.feature].values()
            ) == sum(self.candidate[self.feature].values())
        return runtime_cell_signature_counters_equivalent(
            self.reference[count_feature],
            self.candidate[count_feature],
            self.policy,
        )

    def shape_descriptor_geometry_is_stable(self) -> bool:
        stable_features = self.object_measurement_marker_stable_features(
            ObjectLocationFeatureMarker,
        ) | self.object_measurement_marker_exactly_stable_features(
            ObjectShapeDescriptorFeatureMarker,
        )
        return len(stable_features) >= 3

    def object_measurement_marker_stable_features(
        self,
        marker_type: type[RuntimeMeasurementFeatureSemanticMarker],
    ) -> frozenset[RuntimeMeasurementFeatureKey]:
        stable_features: set[RuntimeMeasurementFeatureKey] = set()
        candidate_keys = self.reference.keys() & self.candidate.keys()
        for candidate_key in candidate_keys:
            if not self._candidate_key_matches_marker(candidate_key, marker_type):
                continue
            reference_values = self.reference[candidate_key]
            candidate_values = self.candidate[candidate_key]
            if not self._feature_values_stable(
                candidate_key,
                reference_values,
                candidate_values,
            ):
                continue
            stable_features.add(candidate_key)
        return frozenset(stable_features)

    def object_measurement_marker_exactly_stable_features(
        self,
        marker_type: type[RuntimeMeasurementFeatureSemanticMarker],
    ) -> frozenset[RuntimeMeasurementFeatureKey]:
        stable_features: set[RuntimeMeasurementFeatureKey] = set()
        candidate_keys = self.reference.keys() & self.candidate.keys()
        for candidate_key in candidate_keys:
            if candidate_key == self.feature:
                continue
            if not self._candidate_key_matches_marker(candidate_key, marker_type):
                continue
            reference_values = self.reference[candidate_key]
            candidate_values = self.candidate[candidate_key]
            if not runtime_cell_signature_counters_equivalent(
                reference_values,
                candidate_values,
                self.policy,
            ):
                continue
            stable_features.add(candidate_key)
        return frozenset(stable_features)

    def _feature_values_stable(
        self,
        feature: RuntimeMeasurementFeatureKey,
        reference_values: Counter[RuntimeCellSignature],
        candidate_values: Counter[RuntimeCellSignature],
    ) -> bool:
        if runtime_cell_signature_counters_equivalent(
            reference_values,
            candidate_values,
            self.policy,
        ):
            return True
        if not self.policy.allow_sparse_object_boundary_jitter:
            return False
        if not feature.subject.scope.is_object:
            return False
        if feature.statistic not in MeasurementStatistic._value2member_map_:
            return False
        return SparseObjectBoundaryStatisticEquivalence.for_enum_member(
            MeasurementStatistic(feature.statistic)
        ).values_equivalent(
            SparseObjectBoundaryEquivalence(
                feature, self.reference, self.candidate, self.policy
            )
        )

    def _candidate_key_matches_marker(
        self,
        candidate_key: RuntimeMeasurementFeatureKey,
        marker_type: type[RuntimeMeasurementFeatureSemanticMarker],
    ) -> bool:
        if not candidate_key.matches_unqualified_subject_value(
            self.feature.subject,
            statistic_owner=MeasurementStatistic,
        ):
            return False
        return object_measurement_feature_matches_marker(
            candidate_key,
            marker_type,
            self.policy,
        )


def _numeric_counters_are_binary(
    reference: Counter[RuntimeCellSignature],
    candidate: Counter[RuntimeCellSignature],
) -> bool:
    numbers: set[float] = set()
    for counter in (reference, candidate):
        for signature in counter:
            numeric = finite_signature_number(signature)
            if numeric is None:
                return False
            numbers.add(numeric)
    return numbers.issubset({0.0, 1.0})
