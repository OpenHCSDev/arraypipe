"""Declaration hooks and cached normalized views for MeasurementDialect."""

from __future__ import annotations

from collections.abc import Iterable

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


