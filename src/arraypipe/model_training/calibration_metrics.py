from __future__ import annotations

from collections.abc import Sequence


def brier_score(probabilities: Sequence[float], outcomes: Sequence[float]) -> float:
    """Exact mean squared error `mean((p_i - y_i)^2)` across `(probability, outcome)` pairs."""
    if len(probabilities) != len(outcomes):
        raise ValueError(
            f"probabilities ({len(probabilities)}) and outcomes ({len(outcomes)}) must have equal length"
        )
    if not probabilities:
        raise ValueError("brier_score requires at least one prediction")
    return sum((float(p) - float(y)) ** 2 for p, y in zip(probabilities, outcomes)) / len(probabilities)


def expected_calibration_error(
    probabilities: Sequence[float],
    outcomes: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Weighted `L1` Expected Calibration Error across `n_bins` uniform probability bins."""
    if len(probabilities) != len(outcomes):
        raise ValueError(
            f"probabilities ({len(probabilities)}) and outcomes ({len(outcomes)}) must have equal length"
        )
    if not probabilities:
        raise ValueError("expected_calibration_error requires at least one prediction")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    total = len(probabilities)
    ece = 0.0
    for bin_idx in range(n_bins):
        lo = bin_idx / n_bins
        hi = (bin_idx + 1) / n_bins
        pairs = [
            (float(p), float(y))
            for p, y in zip(probabilities, outcomes)
            if (lo <= float(p) <= hi if bin_idx == n_bins - 1 else lo <= float(p) < hi)
        ]
        if not pairs:
            continue
        mean_p = sum(p for p, _ in pairs) / len(pairs)
        mean_y = sum(y for _, y in pairs) / len(pairs)
        ece += (len(pairs) / total) * abs(mean_p - mean_y)
    return ece
