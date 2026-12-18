"""Single torch-free owner of the derived Brier calibration thresholds and proper scoring rules.

Every bar is derived from binary chance Brier error (`(1 - 0.5)^2 = 1/4`), so the trainer, the
server and the torch-free clients (`practice.generation`, the closed-loop uncertainty control)
share one set of numbers without importing PyTorch.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from arraypipe.model_training.forgetting_curve import STABLE_RECALL


class KnowabilityTarget:
    """Owns the knowability target and whether wording-confidence comparison is meaningful."""

    target_confidence: float | None

    def binary_knowability_outcomes(self) -> tuple[bool, ...]:
        """The declared binary knowability event; absent and fractional targets contribute none."""
        return (self.target_confidence == 1.0,) if self.target_confidence in (0.0, 1.0) else ()

    @property
    def unknowable(self) -> bool:
        """A ruler target below certainty, including fractional odds. Knowability is not confidence
        in the wording of an answer or abstention: a correct 25%-knowable reading can accompany
        certain wording. Comparing those as disagreement would punish the calibrated reply."""
        return self.target_confidence is not None and self.target_confidence < 1.0


def xlogy(x: float, y: float) -> float:
    """Exact `x * log(y)` with `0 * log(0) = 0` and signed infinity at `y = 0, x != 0`."""
    if math.isnan(x) or math.isnan(y):
        return math.nan
    if x == 0.0:
        return 0.0
    if y == 0.0:
        return math.copysign(math.inf, -x)
    if y < 0.0:
        return math.nan
    return x * math.log(y)


def _betaln(a: float, b: float) -> float:
    """Log Beta function `ln B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)`."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`."""
    tiny = 1e-300
    eps = 3e-16
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betaincc(a: float, b: float, x: float) -> float:
    """Upper regularized incomplete beta `1 - I_x(a, b) = I_{1 - x}(b, a)`."""
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    log_front = a * math.log(x) + b * math.log1p(-x) - _betaln(a, b)
    front = math.exp(log_front) if log_front > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return 1.0 - front * _betacf(a, b, x) / a
    return front * _betacf(b, a, 1.0 - x) / b


@dataclass(frozen=True, kw_only=True)
class CalibrationMetricsFields:
    """Shared proper-scoring calibration receipt fields (`samples`, `brier_score`, `ece`,
    `mean_confidence`, `confident_wrong_surprise`) inherited once by every calibration receipt."""

    brier_score: float
    ece: float
    samples: int
    mean_confidence: float
    confident_wrong_surprise: float


#: Exact binary-chance Brier error `(1 - 0.5)^2 = 1/4`.
CHANCE_BRIER_ERROR: float = 0.25
#: Where right becomes likelier than wrong: the Bayes decision on a binary claim at symmetric loss.
EVEN_ODDS: float = 0.5
#: Unit parity weight between equally terminal epistemic boundaries.
UNIT_WEIGHT: float = 1.0
#: Exact IEEE-754 binary32 machine epsilon (`2^-23`, matching `torch.finfo(torch.float32).eps`).
F32_EPS: float = math.ldexp(1.0, -23)
#: Square root of binary32 epsilon (`~3.45e-4`), probability clamp and finite-difference floor.
F32_PROB_EPS: float = math.sqrt(F32_EPS)
#: Squared binary32 epsilon (`~1.42e-14`), variance and denominator numerical floor.
F32_SQ_EPS: float = F32_EPS * F32_EPS


@dataclass(frozen=True)
class BoundEpistemicScore:
    """A `CalibratedEpistemicPrior` bound to one `(outcome, confidence)` pair for proper Brier scoring."""

    prior_cls: type[CalibratedEpistemicPrior]
    outcome: float
    confidence: float

    def brier_error(self) -> float:
        """Exact squared calibration error `(y - p)^2` on clamped probabilities."""
        y = max(0.0, min(1.0, float(self.outcome)))
        p = max(0.0, min(1.0, float(self.confidence)))
        return (y - p) ** 2

    def brier_score_credit(self) -> float:
        """Strictly proper orientation `1 - (y - p)^2 in [0, 1]`."""
        return 1.0 - self.brier_error()

    def miss_surprise(self) -> float:
        """The Brier error the miss share of an outcome pays at confidence `p`: `(1 - y) p^2`.

        A miss at 0.99 costs 0.98, a miss at 0.1 costs 0.01, a hit costs nothing. Continuous and
        proper: no cutoff decides which misses were "confident"."""
        y = max(0.0, min(1.0, float(self.outcome)))
        p = max(0.0, min(1.0, float(self.confidence)))
        return (1.0 - y) * p * p

    def proper_reward_delta(self) -> float:
        """Strictly proper Brier credit. A confident miss already pays `p^2` there; any extra
        penalty on top would make the reward improper and teach underconfidence."""
        return self.prior_cls.brier_weight * self.brier_score_credit()


class CalibratedEpistemicPrior:
    """Single owner of derived Brier scoring thresholds, reward shaping, and surprise math."""

    brier_weight: ClassVar[float] = CHANCE_BRIER_ERROR
    bce_weight: ClassVar[float] = CHANCE_BRIER_ERROR
    joint_brier_loss_weight: ClassVar[float] = CHANCE_BRIER_ERROR
    #: Interior sequence tokens carry partial evidence (`EVEN_ODDS = 1/2` relative to terminal parity).
    interior_brier_weight: ClassVar[float] = EVEN_ODDS
    #: Pre-answer boundary stands at exact `1:1` parity with terminal Brier supervision.
    pre_answer_brier_weight: ClassVar[float] = UNIT_WEIGHT
    #: A confidence is a claim to be right once right is likelier than wrong.
    min_halt_confidence: ClassVar[float] = EVEN_ODDS
    #: Mastery without a verifier: as sure as FSRS is of a stable memory.
    self_sensed_mastery_confidence: ClassVar[float] = STABLE_RECALL
    #: Symmetric with `min_halt_confidence = EVEN_ODDS` at the halt/continue decision boundary.
    halt_uncertainty_penalty_weight: ClassVar[float] = EVEN_ODDS

    @classmethod
    def derived_boundary_weights(
        cls,
        *,
        pre_answer_brier: float | None = None,
        terminal_brier: float | None = None,
    ) -> tuple[float, float]:
        """Derive `(interior_weight, pre_answer_weight)` from live boundary Brier telemetry.

        When live pre-answer Brier lags terminal Brier, boosts pre-answer weight proportionally to
        the deficit ratio `pre_answer_brier / max(terminal_brier, CHANCE_BRIER_ERROR)` (bounded to
        `[UNIT_WEIGHT, 1 / CHANCE_BRIER_ERROR]`); otherwise returns the structural prior pair.
        """
        if pre_answer_brier is None or terminal_brier is None:
            return (float(cls.interior_brier_weight), float(cls.pre_answer_brier_weight))
        denom = max(float(terminal_brier), CHANCE_BRIER_ERROR)
        ratio = max(UNIT_WEIGHT, min(1.0 / CHANCE_BRIER_ERROR, float(pre_answer_brier) / denom))
        return (float(cls.interior_brier_weight), float(cls.pre_answer_brier_weight) * ratio)

    @classmethod
    def derived_flatten_epsilon(cls, rolling_brier: float = CHANCE_BRIER_ERROR) -> float:
        """The confidence's own noise: its RMS calibration error `sqrt(Brier)`. A change in
        confidence smaller than that is not progress. With no calibration evidence the head is
        read as uninformed (chance Brier), so only a half-interval jump counts."""
        return math.sqrt(max(0.0, float(rolling_brier)))

    @classmethod
    def derived_safety_max_attempts(cls, *, flatten_epsilon: float | None = None) -> int:
        """The first attempt plus as many noise-sized steps as fit between even odds and certainty."""
        eps = cls.derived_flatten_epsilon() if flatten_epsilon is None else float(flatten_epsilon)
        return 1 + math.ceil((1.0 - EVEN_ODDS) / eps)

    @classmethod
    def epistemic_score(cls, outcome: float, confidence: float) -> BoundEpistemicScore:
        """Bind `(outcome, confidence)` once for Brier error, credit, miss surprise, and proper reward deltas."""
        return BoundEpistemicScore(cls, outcome, confidence)

    @classmethod
    def mean_miss_surprise(
        cls, confidences: Iterable[float], outcomes: Iterable[float]
    ) -> float:
        """Mean `miss_surprise` over paired readings; 0 when there are none."""
        surprises = [
            cls.epistemic_score(y, p).miss_surprise() for p, y in zip(confidences, outcomes, strict=True)
        ]
        return sum(surprises) / len(surprises) if surprises else 0.0

    @classmethod
    def mastery_posterior(cls, passes: float, fails: float) -> float:
        """`P(accuracy >= STABLE_RECALL | passes, fails)` under a Jeffreys `Beta(1/2, 1/2)` prior:
        how sure the evidence makes us the skill is recalled as well as FSRS calls a memory stable.
        A handful of passes already says something; nothing needs a minimum sample count."""
        return float(_betaincc(EVEN_ODDS + passes, EVEN_ODDS + fails, STABLE_RECALL))

    @classmethod
    def calibration_log_bayes_factor(
        cls, confidences: Sequence[float], outcomes: Sequence[float]
    ) -> float:
        """Log evidence that the confidences predict the outcomes, against the best reader that
        ignores them: one unknown success rate under a Jeffreys prior. Positive when the model's own
        probabilities explain its hits and misses better than any constant could; a single miss at
        `p = 1` (or hit at `p = 0`) is infinitely surprising."""
        log_likelihood = 0.0
        passes = 0.0
        for p, y in zip(confidences, outcomes, strict=True):
            q = max(0.0, min(1.0, float(p)))
            hit = max(0.0, min(1.0, float(y)))
            log_likelihood += float(xlogy(hit, q) + xlogy(1.0 - hit, 1.0 - q))
            passes += hit
        fails = len(outcomes) - passes
        log_marginal = float(
            _betaln(EVEN_ODDS + passes, EVEN_ODDS + fails) - _betaln(EVEN_ODDS, EVEN_ODDS)
        )
        return log_likelihood - log_marginal

    @classmethod
    def abstention_reward_delta(
        cls,
        confidence: float,
        *,
        correct: bool,
        abstained: bool,
        unanswerable: bool = False,
    ) -> float:
        """Proper-scoring-rule reward delta that protects calibration under RLVR.

        - On unanswerable / epistemic-boundary prompts: abstaining with low confidence earns full
          proper-scoring credit, whereas guessing overconfidently incurs the hallucination penalty.
        - On answerable prompts: calibrated abstention avoids the confident-wrong penalty without
          exceeding the credit of a calibrated correct answer.
        """
        p = max(0.0, min(1.0, float(confidence)))
        miss = cls.epistemic_score(0.0, p)
        if unanswerable:
            if abstained:
                return cls.brier_weight * miss.brier_score_credit()
            return miss.proper_reward_delta()
        if abstained:
            return cls.brier_weight * (EVEN_ODDS * miss.brier_score_credit())
        return cls.epistemic_score(1.0 if correct else 0.0, p).proper_reward_delta()


class ProvidesResolvedLrScale:
    """Cooperative-MI root seam resolving an auxiliary module's LR multiplier against `backbone_lr`."""

    lr_scale: ClassVar[float] = UNIT_WEIGHT

    def resolved_lr_scale(
        self,
        backbone_lr: float,
        *,
        hidden_size: int | None = None,
        feature_sq_norm: float | None = None,
        feature_l1_norm: float | None = None,
    ) -> float:
        """Multiplicative LR scale applied to this auxiliary run's parameters."""
        del backbone_lr, hidden_size, feature_sq_norm, feature_l1_norm
        return float(self.lr_scale)

    def bound_probed_lr_scale(
        self,
        probed_scale: float,
        *,
        backbone_lr: float,
        hidden_size: int | None = None,
    ) -> float:
        """Optionally bound a live-probed LR scale by this run's analytical step-size ceiling."""
        del backbone_lr, hidden_size
        return float(probed_scale)


def derived_linear_probe_lr(
    *,
    backbone_lr: float = 0.0,
    hidden_size: int | None = None,
    feature_sq_norm: float | None = None,
    feature_l1_norm: float | None = None,
) -> float:
    """Exact Lipschitz / AdamW unit-logit LR for a zero-init linear probe."""
    if feature_sq_norm is not None:
        sq = float(feature_sq_norm)
        if sq <= 0.0 or not math.isfinite(sq):
            raise ValueError(f"feature_sq_norm must be finite and > 0, got {feature_sq_norm}")
        return UNIT_WEIGHT / sq
    if feature_l1_norm is not None:
        l1 = float(feature_l1_norm)
        if l1 <= 0.0 or not math.isfinite(l1):
            raise ValueError(f"feature_l1_norm must be finite and > 0, got {feature_l1_norm}")
        return UNIT_WEIGHT / l1
    if hidden_size is not None:
        width = int(hidden_size)
        if width < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        return UNIT_WEIGHT / float(width)
    base = max(0.0, float(backbone_lr))
    return CHANCE_BRIER_ERROR * math.sqrt(base)

def adamw_calibration_lr_cap(
    *,
    hidden_size: int | None = None,
    feature_l1_norm: float | None = None,
    beta1: float = 0.9,
) -> float:
    """Critically-damped AdamW calibration LR ceiling shared by every stage (`Stage0b`,
    `Stage0Self`, `Stage0Vision`, `SFT`, `RLVR`).

    AdamW normalizes its first-moment EMA by `(1 - beta1)` so per-step weight updates stay
    bounded by `+/- lr`, giving max single-step logit excursion `lr * ||h||_1`. Bounding that
    excursion by `CHANCE_BRIER_ERROR = 0.25` (`|Δp| <= 0.0625` at `p = 0.5`) prevents
    `ConfidenceHead` limit-cycle oscillations without choking calibration on the transient
    mid-confidence ECE hump (`CHANCE_BRIER_ERROR / l1`, ~3.0e-4 at `l1 = 820`).
    """
    if not (0.0 <= float(beta1) < 1.0):
        raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
    if feature_l1_norm is not None:
        l1 = float(feature_l1_norm)
        if l1 <= 0.0 or not math.isfinite(l1):
            raise ValueError(f"feature_l1_norm must be finite and > 0, got {feature_l1_norm}")
    elif hidden_size is not None:
        width = int(hidden_size)
        if width < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        l1 = float(width)
    else:
        raise ValueError("adamw_calibration_lr_cap requires hidden_size or feature_l1_norm")
    return CHANCE_BRIER_ERROR / max(1.0, l1)

def calibration_head_lr(
    backbone_lr: float,
    *,
    hidden_size: int | None = None,
    feature_sq_norm: float | None = None,
    feature_l1_norm: float | None = None,
    beta1: float = 0.9,
) -> float:
    """Critically-damped AdamW `ConfidenceHead` LR shared by every stage (`Stage0b`,
    `Stage0Self`, `Stage0Vision`, `Stage2`, `Stage3`, `SFT`, `RLVR`)."""
    base = float(backbone_lr)
    floor = derived_linear_probe_lr(
        backbone_lr=base,
        hidden_size=hidden_size,
        feature_sq_norm=feature_sq_norm,
        feature_l1_norm=feature_l1_norm,
    )
    candidate = max(base, floor)
    if feature_l1_norm is not None or hidden_size is not None:
        cap = adamw_calibration_lr_cap(
            hidden_size=hidden_size,
            feature_l1_norm=feature_l1_norm,
            beta1=beta1,
        )
        return min(candidate, cap)
    return candidate

def calibration_lr_scale(
    backbone_lr: float,
    *,
    hidden_size: int | None = None,
    feature_sq_norm: float | None = None,
    feature_l1_norm: float | None = None,
    beta1: float = 0.9,
) -> float:
    """Relative LR multiplier mapping `backbone_lr` to `calibration_head_lr`."""
    base = float(backbone_lr)
    if base <= 0.0:
        return UNIT_WEIGHT
    return calibration_head_lr(
        base,
        hidden_size=hidden_size,
        feature_sq_norm=feature_sq_norm,
        feature_l1_norm=feature_l1_norm,
        beta1=beta1,
    ) / base



class LinearProbeLrFloorCapability(ProvidesResolvedLrScale):
    """Cooperative-MI capability deriving the LR floor for zero-init linear probes & `log_vars`.

    For a sigmoid linear probe `p = sigmoid(w^T h + b)`, BCE/Brier smoothness is bounded by
    `L = CHANCE_BRIER_ERROR * E[||h||_2^2]`, giving a safe step `CHANCE_BRIER_ERROR / L = 1 / E[||h||_2^2]`:
    - Live feature squared norm (`feature_sq_norm = mean(||h||_2^2)`): `eta = 1 / feature_sq_norm`.
    - Live feature L1 norm (`feature_l1_norm = mean(||h||_1)`): `eta = 1 / feature_l1_norm` (exact
      AdamW unit-logit step `|Delta z| = 1`).
    - Pre-batch RMS-normalized width (`hidden_size`, where `E[||h||_2^2] = hidden_size`):
      `eta = 1 / hidden_size` (exact continuous limit of `feature_sq_norm` at unit RMS).
    - Width-free fallback (only `backbone_lr` supplied): `CHANCE_BRIER_ERROR * sqrt(backbone_lr)`.
    """

    @classmethod
    def derived_linear_probe_lr(
        cls,
        *,
        backbone_lr: float = 0.0,
        hidden_size: int | None = None,
        feature_sq_norm: float | None = None,
        feature_l1_norm: float | None = None,
    ) -> float:
        """Exact Lipschitz / AdamW unit-logit LR for a zero-init linear probe (overridable by subclasses)."""
        return derived_linear_probe_lr(
            backbone_lr=backbone_lr,
            hidden_size=hidden_size,
            feature_sq_norm=feature_sq_norm,
            feature_l1_norm=feature_l1_norm,
        )

    @classmethod
    def adamw_calibration_lr_cap(
        cls,
        *,
        hidden_size: int | None = None,
        feature_l1_norm: float | None = None,
        beta1: float = 0.9,
    ) -> float:
        return adamw_calibration_lr_cap(
            hidden_size=hidden_size,
            feature_l1_norm=feature_l1_norm,
            beta1=beta1,
        )

    @classmethod
    def calibration_head_lr(
        cls,
        backbone_lr: float,
        *,
        hidden_size: int | None = None,
        feature_sq_norm: float | None = None,
        feature_l1_norm: float | None = None,
        beta1: float = 0.9,
    ) -> float:
        """Critically-damped AdamW `ConfidenceHead` LR dispatching polymorphically through `cls.derived_linear_probe_lr`."""
        base = float(backbone_lr)
        floor = cls.derived_linear_probe_lr(
            backbone_lr=base,
            hidden_size=hidden_size,
            feature_sq_norm=feature_sq_norm,
            feature_l1_norm=feature_l1_norm,
        )
        candidate = max(base, floor)
        if feature_l1_norm is not None or hidden_size is not None:
            cap = cls.adamw_calibration_lr_cap(
                hidden_size=hidden_size,
                feature_l1_norm=feature_l1_norm,
                beta1=beta1,
            )
            return min(candidate, cap)
        return candidate

    def resolved_lr_scale(
        self,
        backbone_lr: float,
        *,
        hidden_size: int | None = None,
        feature_sq_norm: float | None = None,
        feature_l1_norm: float | None = None,
    ) -> float:
        base = float(backbone_lr)
        calib_scale = (
            UNIT_WEIGHT
            if base <= 0.0
            else self.calibration_head_lr(
                base,
                hidden_size=hidden_size,
                feature_sq_norm=feature_sq_norm,
                feature_l1_norm=feature_l1_norm,
            )
            / base
        )
        return max(
            super().resolved_lr_scale(
                backbone_lr,
                hidden_size=hidden_size,
                feature_sq_norm=feature_sq_norm,
                feature_l1_norm=feature_l1_norm,
            ),
            calib_scale,
        )


@dataclass(frozen=True)
class CalibrationInputs(CalibratedEpistemicPrior):
    """Resolve the event scored by Brier without turning knowability into answer correctness.

    An explicit knowability prior is the target, including certainty and fractional odds.
    Only evaluations without a declared prior use empirical correctness. A correct knowability
    reading does not rescue an incorrect answer; its separate answer grade still fails.
    """

    target_confidence: float | None = None
    passed: bool | None = None

    def outcome(self) -> float | None:
        if self.target_confidence is not None:
            return float(self.target_confidence)
        return None if self.passed is None else float(self.passed)

