from __future__ import annotations

import itertools
import math
import statistics
from abc import ABC, abstractmethod
from collections.abc import Callable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import ClassVar, Self

from metaclass_registry.declared_family import DeclaredFamily


def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_upper_tail(t_val: float, df: int) -> float:
    x = df / (df + t_val * t_val)
    return 0.5 * _betainc(0.5 * df, 0.5, x)


def _student_t_ppf_upper(tail: float, df: int) -> float:
    """Upper-tail Student-t quantile: solve P(T >= t) = tail for 0 < tail < 0.5."""
    if df == 1:
        return math.tan(math.pi * (0.5 - tail))
    if df == 2:
        p = 1.0 - tail
        return (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))
    lo, hi = 0.0, 1.0
    while _student_t_upper_tail(hi, df) > tail:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_upper_tail(mid, df) > tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class PairedGain:
    """How much a held-out eval improved on an earlier one over the same held-out units: the mean
    per-unit drop and its standard error. Real when the drop is larger than its own noise."""

    REGRESSION_Z_SIGMA: ClassVar[float] = 2.0

    mean: float
    standard_error: float

    @property
    def real(self) -> bool:
        return self.mean > self.standard_error

    def regression_floor(self, *, z_sigma: float = REGRESSION_Z_SIGMA) -> float:
        """The smallest worsening this gain's own noise cannot explain away (`z_sigma * se`)."""
        return z_sigma * self.standard_error

    def significant_regression(self, *, z_sigma: float = REGRESSION_Z_SIGMA) -> bool:
        """True when this gain is a statistically significant worsening (`-mean > z_sigma * se`)."""
        return -self.mean > self.regression_floor(z_sigma=z_sigma)

    @classmethod
    def family_z_sigma(cls, *, tests: int, units: int) -> float:
        """The threshold each of `tests` regression checks over `units` paired units needs so that,
        together, they flag a false regression no more often than one check at `REGRESSION_Z_SIGMA`:
        Bonferroni over the checks, Student-t on `units - 1` degrees of freedom (a mean over a few
        units has heavier tails than the normal `REGRESSION_Z_SIGMA` assumes)."""
        tail = NormalDist().cdf(-cls.REGRESSION_Z_SIGMA) / max(1, tests)
        return _student_t_ppf_upper(tail, max(1, units - 1))

    def negated(self) -> PairedGain:
        return PairedGain(mean=-self.mean, standard_error=self.standard_error)

    def minus(self, other: PairedGain) -> PairedGain:
        """The gap between two independent effects; their noise adds in quadrature."""
        return PairedGain(
            mean=self.mean - other.mean,
            standard_error=math.hypot(self.standard_error, other.standard_error),
        )

    @classmethod
    def of_samples(cls, values: Sequence[float]) -> PairedGain:
        """The mean of independent per-unit effects; one unit carries no noise estimate, so no
        evidence."""
        if len(values) < 2:
            return cls(mean=statistics.fmean(values) if values else 0.0, standard_error=math.inf)
        return cls(
            mean=statistics.fmean(values),
            standard_error=statistics.stdev(values) / math.sqrt(len(values)),
        )

    @classmethod
    def unmeasured(cls) -> PairedGain:
        """Zero-evidence paired gain when a scalar metric could not be computed."""
        return cls(mean=0.0, standard_error=math.inf)

    @classmethod
    def of_correlation(cls, r: float, count: int) -> PairedGain:
        """A correlation against zero on Fisher's z scale, where its noise is `1/sqrt(n-3)`."""
        if count <= 3:
            return cls.unmeasured()
        z = math.copysign(math.inf, r) if abs(r) >= 1.0 else math.atanh(r)
        return cls(mean=z, standard_error=1.0 / math.sqrt(count - 3))

    @classmethod
    def of_auroc(cls, auroc: float, positives: int, negatives: int) -> PairedGain:
        """AUROC against coin-flip ranking (1/2), with Hanley and McNeil's standard error."""
        if positives == 0 or negatives == 0:
            return cls.unmeasured()
        q1 = auroc / (2.0 - auroc)
        q2 = 2.0 * auroc * auroc / (1.0 + auroc)
        variance = (
            auroc * (1.0 - auroc)
            + (positives - 1) * (q1 - auroc * auroc)
            + (negatives - 1) * (q2 - auroc * auroc)
        ) / (positives * negatives)
        return cls(mean=auroc - 0.5, standard_error=math.sqrt(max(variance, 0.0)))


    @classmethod
    def of_unit_drops(
        cls,
        earlier: Sequence[float],
        current: Sequence[float],
    ) -> PairedGain:
        if len(earlier) != len(current):
            raise ValueError(
                f"held-out samples compare unit by unit: {len(earlier)} units vs {len(current)}"
            )
        drops = [before - after for before, after in zip(earlier, current, strict=True)]
        spread = statistics.stdev(drops) / math.sqrt(len(drops)) if len(drops) > 1 else 0.0
        return cls(mean=statistics.fmean(drops), standard_error=spread)

class HeldOutObservation(ABC):
    """One held-out evaluation handed to `PlateauTracker` and stage stop monitors.

    An eligible `HeldOutSample` can establish a new best and reset plateau patience; a
    `VetoedHeldOutSample` (rejected by a live probe veto) is still observed so plateau patience
    advances, while never overwriting `best`, `best_step`, or `improvement_gap`.
    """

    best_eligible: ClassVar[bool]

    @abstractmethod
    def held_out_sample(self) -> HeldOutSample:
        """Return the underlying per-unit `HeldOutSample`."""

    @abstractmethod
    def apply_to_plateau(self, tracker: PlateauTracker, *, step: int) -> PlateauReading:
        """Apply this observation to `tracker` at `step` and return the resulting reading."""


class HeldOutMetric(ABC):
    """A held-out metric participating in `PlateauTracker`."""

    _PREFIX_DECODERS: ClassVar[dict[str, Callable[[str], HeldOutMetric]]] = {}

    @property
    @abstractmethod
    def label(self) -> str:
        """How logs and receipts name this metric."""

    def to_wire(self) -> str:
        return self.label

    @classmethod
    def register_prefix_decoder(
        cls,
        prefix: str,
        decoder: Callable[[str], HeldOutMetric],
    ) -> None:
        cls._PREFIX_DECODERS[prefix] = decoder

    @classmethod
    def from_wire(cls, data: object) -> HeldOutMetric:
        """Decode a metric label using registered prefix decoders or declared named metrics."""
        label = str(data)
        for prefix, decoder in cls._PREFIX_DECODERS.items():
            suffix = label.removeprefix(prefix)
            if suffix != label:
                return decoder(suffix)
        return NamedHeldOutMetric.member_named(label)()


@dataclass(frozen=True)
class NamedHeldOutMetric(HeldOutMetric, DeclaredFamily, affix="Metric", declared_name=None):
    """A metric declared once by name: every instance of a member is the same metric."""

    @property
    def label(self) -> str:
        return self.declared_name


@dataclass(frozen=True)
class PrimaryMetric(NamedHeldOutMetric):
    """The sample's own values: the objective its stage minimizes."""


@dataclass(frozen=True)
class LossMetric(NamedHeldOutMetric):
    """Standard held-out scalar loss metric."""


@dataclass(frozen=True)
class AuxiliaryMetric(NamedHeldOutMetric):
    """Standard held-out auxiliary / companion metric."""


@dataclass(frozen=True)
class HeldOutSample(HeldOutObservation):
    """One eligible held-out eval: the primary metric (lower is better) on each fixed held-out
    unit, in the same order at every eval, plus any named companion metric samples evaluated at
    the same step so `PlateauTracker` judges multi-metric stopping and simultaneous non-regression
    checkpoint promotion in one family."""

    best_eligible: ClassVar[bool] = True
    values: tuple[float, ...]
    companions: tuple[tuple[HeldOutMetric, HeldOutSample], ...] = ()

    @classmethod
    def of(cls, values: Iterable[float]) -> HeldOutSample:
        sample = cls(tuple(float(value) for value in values))
        if not sample.values or not all(math.isfinite(value) for value in sample.values):
            raise ValueError(f"a held-out sample needs finite values, got {sample.values!r}")
        return sample

    @property
    def mean(self) -> float:
        return statistics.fmean(self.values)

    def comparable_to(self, earlier: HeldOutSample) -> bool:
        """True when `self` and `earlier` can be compared unit-by-unit."""
        return len(earlier.values) == len(self.values)

    def with_companions(self, companions: Mapping[HeldOutMetric, HeldOutSample]) -> HeldOutSample:
        """Return a copy carrying additional companion metrics (lower is better)."""
        if not companions:
            return self
        if PrimaryMetric() in companions:
            raise ValueError("the primary metric is the sample itself, never a companion")
        merged = {**dict(self.companions), **companions}
        return replace(self, companions=tuple(sorted(merged.items(), key=lambda item: item[0].label)))

    def metric_samples(self) -> tuple[tuple[HeldOutMetric, HeldOutSample], ...]:
        """Primary sample plus every attached companion sample, in deterministic order."""
        return ((PrimaryMetric(), self), *self.companions)

    def held_out_sample(self) -> HeldOutSample:
        return self

    def apply_to_plateau(self, tracker: PlateauTracker, *, step: int) -> PlateauReading:
        return tracker.observe_eligible(self, step=step)

    def gain_over(self, earlier: HeldOutSample) -> PairedGain:
        return PairedGain.of_unit_drops(earlier.values, self.values)


@dataclass(frozen=True)
class IneligibleHeldOutObservation(HeldOutObservation):
    """Held-out evaluation wrapper ineligible to promote `best_checkpoint`."""

    best_eligible: ClassVar[bool] = False
    sample: HeldOutSample

    def held_out_sample(self) -> HeldOutSample:
        return self.sample


@dataclass(frozen=True)
class VetoedHeldOutSample(IneligibleHeldOutObservation):
    """A held-out eval vetoed by live behavioral probes: counts toward plateau patience without
    ever updating `best`, `best_step`, or `improvement_gap`."""

    def apply_to_plateau(self, tracker: PlateauTracker, *, step: int) -> PlateauReading:
        return tracker.observe_vetoed(self.sample, step=step)


@dataclass(frozen=True)
class CurriculumAcquiringObservation(IneligibleHeldOutObservation):
    """A held-out eval taken while curriculum difficulty is still unlocking (`active_fraction < 1.0`):
    never promotes `best` and never advances plateau patience, resetting the plateau baseline cleanly
    until 100% curriculum difficulty is unlocked."""

    def apply_to_plateau(self, tracker: PlateauTracker, *, step: int) -> PlateauReading:
        return tracker.observe_curriculum_acquiring(self.sample, step=step)


class CheckpointEligibility(ABC):
    """Nominal verdict on whether an evaluated step may promote `best_checkpoint` and `PlateauTracker`."""

    allows_best: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def wrap_observation(cls, sample: HeldOutSample) -> HeldOutObservation:
        """Return `sample` (if eligible), `VetoedHeldOutSample` (if vetoed), or `CurriculumAcquiringObservation`."""

    @classmethod
    def run_if_eligible(cls, action: Callable[[], None]) -> bool:
        """Invoke `action` and return `True` if eligible; no-op and return `False` if not."""
        del action
        return False

    @classmethod
    def run_if_vetoed(cls, action: Callable[[], None]) -> bool:
        """Invoke `action` and return `True` if probe-vetoed; no-op and return `False` otherwise."""
        del action
        return False

    @classmethod
    def from_verdict(cls, verdict: bool | None) -> type[CheckpointEligibility]:
        """Decode an `on_eval` callback return value (`False` vetoes; `True`/`None` allows)."""
        return VetoedCheckpoint if verdict is False else EligibleCheckpoint

    @classmethod
    def with_curriculum_active_fraction(cls, active_fraction: float) -> type[CheckpointEligibility]:
        """Defer best-checkpoint promotion and plateau stopping until full curriculum difficulty unlocks."""
        if float(active_fraction) < 1.0:
            return CurriculumAcquiringCheckpoint
        return cls


class EligibleCheckpoint(CheckpointEligibility):
    """Evaluated step passed live probes and may promote `best_checkpoint` and `PlateauTracker`."""

    allows_best: ClassVar[bool] = True

    @classmethod
    def wrap_observation(cls, sample: HeldOutSample) -> HeldOutObservation:
        return sample

    @classmethod
    def run_if_eligible(cls, action: Callable[[], None]) -> bool:
        action()
        return True


class VetoedCheckpoint(CheckpointEligibility):
    """Evaluated step was vetoed by live probes; never promotes `best_checkpoint` or resets plateau."""

    @classmethod
    def wrap_observation(cls, sample: HeldOutSample) -> HeldOutObservation:
        return VetoedHeldOutSample(sample)

    @classmethod
    def run_if_vetoed(cls, action: Callable[[], None]) -> bool:
        action()
        return True


class CurriculumAcquiringCheckpoint(CheckpointEligibility):
    """Evaluated step ran while curriculum difficulty was still unlocking (`active_fraction < 1.0`)."""

    @classmethod
    def wrap_observation(cls, sample: HeldOutSample) -> HeldOutObservation:
        return CurriculumAcquiringObservation(sample)


@dataclass(frozen=True, kw_only=True)
class PlateauMetricStatusFields:
    """Shared multi-metric plateau status fields composed across readings, summaries, and step decisions."""

    active_metrics: tuple[HeldOutMetric, ...] = ()
    regressed_metrics: tuple[HeldOutMetric, ...] = ()


@dataclass(frozen=True, kw_only=True)
class PlateauDecisionFields(PlateauMetricStatusFields):
    """Shared stop/promote decision fields inherited by stage plateau monitor step decisions."""

    should_stop: bool = False
    promotes_best: bool = False

    @classmethod
    def judged(cls, reading: PlateauReading, **decision: object) -> Self:
        """The decision a plateau `reading` carries (what it promotes, which metrics are still active and
        which regressed), plus what this eval decided beyond it: whether to stop, and why."""
        factory: Callable[..., Self] = cls
        return factory(
            promotes_best=reading.promotes_best,
            active_metrics=reading.active_metrics,
            regressed_metrics=reading.regressed_metrics,
            **decision,
        )


@dataclass(frozen=True, kw_only=True)
class PlateauPatienceFields:
    """Shared patience window fields inherited by plateau outcomes, readings, and stop summaries."""

    steps_since_best: int
    patience: int


@dataclass(frozen=True, kw_only=True)
class PlateauOutcomeFields(PlateauPatienceFields):
    """Shared per-eval plateau judgement fields inherited by `_MetricStepOutcome` and `PlateauReading`."""

    improved: bool
    gain: PairedGain

    @property
    def out_of_patience(self) -> bool:
        """No real improvement for longer than improvement has taken on this run."""
        return not self.improved and self.steps_since_best > self.patience


@dataclass(frozen=True, kw_only=True)
class _MetricStepOutcome(PlateauOutcomeFields):
    """Single-metric plateau outcome used internally by `PlateauTracker`."""


@dataclass
class _MetricPlateauState:
    """Per-metric plateau patience state inside `PlateauTracker`."""

    best: HeldOutSample | None = None
    patience_anchor_step: int = 0
    improvement_gap: int = 0
    vetoed_best: HeldOutSample | None = None

    def patience(self, min_steps: int) -> int:
        return max(min_steps, self.improvement_gap)

    def _advance_patience_anchor(self, step: int) -> None:
        self.improvement_gap = step - self.patience_anchor_step
        self.patience_anchor_step = step

    def _step_outcome(
        self,
        *,
        improved: bool,
        gain: PairedGain,
        step: int,
        min_steps: int,
    ) -> _MetricStepOutcome:
        return _MetricStepOutcome(
            improved=improved,
            gain=gain,
            steps_since_best=step - self.patience_anchor_step,
            patience=self.patience(min_steps),
        )

    def observe_eligible(self, sample: HeldOutSample, *, step: int, min_steps: int) -> _MetricStepOutcome:
        if self.best is None or not sample.comparable_to(self.best):
            self.best = sample
            self.patience_anchor_step = step
            self.improvement_gap = 0
            self.vetoed_best = None
            return self._step_outcome(improved=True, gain=PairedGain(0.0, 0.0), step=step, min_steps=min_steps)
        gain = sample.gain_over(self.best)
        if gain.real:
            self._advance_patience_anchor(step)
            self.best = sample
            self.vetoed_best = None
        return self._step_outcome(improved=gain.real, gain=gain, step=step, min_steps=min_steps)

    def observe_vetoed(self, sample: HeldOutSample, *, step: int, min_steps: int) -> _MetricStepOutcome:
        eligible_best = self.best
        if eligible_best is not None and sample.comparable_to(eligible_best):
            gain = sample.gain_over(eligible_best)
            has_eligible_best = True
        else:
            gain = PairedGain(0.0, 0.0)
            has_eligible_best = False
            if self.patience_anchor_step == 0:
                self.patience_anchor_step = step
        vetoed_improved = False
        if self.vetoed_best is None or not sample.comparable_to(self.vetoed_best):
            self.vetoed_best = sample
            if has_eligible_best and gain.real:
                self._advance_patience_anchor(step)
                vetoed_improved = True
        else:
            vetoed_gain = sample.gain_over(self.vetoed_best)
            if vetoed_gain.real:
                self.vetoed_best = sample
                self._advance_patience_anchor(step)
                vetoed_improved = True
        return self._step_outcome(improved=vetoed_improved, gain=gain, step=step, min_steps=min_steps)

    def reset_patience_for_decay(self, *, step: int) -> None:
        self.patience_anchor_step = step
        self.improvement_gap = 0
        self.vetoed_best = None


@dataclass(frozen=True, kw_only=True)
class PlateauReading(PlateauMetricStatusFields, PlateauOutcomeFields):
    """One held-out eval judged against the best one so far across primary and companion metrics."""

    best_mean: float
    promotes_best: bool = False
    improved_metrics: tuple[HeldOutMetric, ...] = ()
    metric_gains: tuple[tuple[HeldOutMetric, PairedGain], ...] = ()

    def format_status(self) -> str:
        """Concise multi-metric plateau status string for live training logs."""
        parts: list[str] = []
        if self.improved_metrics:
            parts.append(f"improved={','.join(m.label for m in self.improved_metrics)}")
        if self.active_metrics:
            parts.append(f"active={','.join(m.label for m in self.active_metrics)}")
        if self.regressed_metrics:
            parts.append(f"regressed={','.join(m.label for m in self.regressed_metrics)}")
        return " ".join(parts)


class PlateauAnchor(ABC):
    """What a `PlateauTracker` promotion has to beat."""

    @abstractmethod
    def judge(self, sample: HeldOutSample) -> tuple[bool, tuple[HeldOutMetric, ...]]:
        """`(promotes, regressed metrics)` for an eligible `sample`."""

    @abstractmethod
    def best_mean(self, sample: HeldOutSample) -> float:
        """The accepted best's mean, for reporting beside `sample`."""

    def patience_anchor_after_veto(self, anchor_step: int, *, step: int) -> int:
        """Where the patience clock stands after a vetoed eval at `step`: an anchored best keeps it."""
        del step
        return anchor_step


@dataclass(frozen=True)
class AnchoredBest(PlateauAnchor):
    """The accepted best bundle: a promotion needs one comparable metric to really improve over it
    and none to significantly regress."""

    sample: HeldOutSample

    def judge(self, sample: HeldOutSample) -> tuple[bool, tuple[HeldOutMetric, ...]]:
        """Promotes when the primary metric (the objective) really improved and no comparable metric
        significantly regressed. Each regression check uses the family threshold over all of them, so
        a bundle of many metrics is not flagged by its own noise."""
        prev_by_name = dict(self.sample.metric_samples())
        compared = tuple(
            (name, metric_sample, prev_by_name[name])
            for name, metric_sample in sample.metric_samples()
            if name in prev_by_name and metric_sample.comparable_to(prev_by_name[name])
        )
        regressed = tuple(
            name
            for name, metric_sample, prev_sample in compared
            if metric_sample.gain_over(prev_sample).significant_regression(
                z_sigma=PairedGain.family_z_sigma(tests=len(compared), units=len(metric_sample.values))
            )
        )
        primary_improved = sample.comparable_to(self.sample) and sample.gain_over(self.sample).real
        return primary_improved and not regressed, regressed

    def best_mean(self, sample: HeldOutSample) -> float:
        del sample
        return self.sample.mean


class CurriculumUnanchored(PlateauAnchor):
    """No baseline while curriculum difficulty is still unlocking: the first full-difficulty eval
    becomes the baseline. Only a curriculum-gated tracker is ever in this state."""

    def judge(self, sample: HeldOutSample) -> tuple[bool, tuple[HeldOutMetric, ...]]:
        del sample
        return True, ()

    def best_mean(self, sample: HeldOutSample) -> float:
        return sample.mean

    def patience_anchor_after_veto(self, anchor_step: int, *, step: int) -> int:
        """Nothing anchored the clock yet: the first vetoed eval starts it."""
        return step if anchor_step == 0 else anchor_step


class TrackerStart(ABC):
    """What a `PlateauTracker` judges its first eval against; every tracker states it at construction."""

    step: int

    @abstractmethod
    def anchor(self) -> PlateauAnchor: ...

    @abstractmethod
    def metric_states(self) -> dict[HeldOutMetric, _MetricPlateauState]: ...

    @abstractmethod
    def accepted_mean(self) -> float:
        """The mean a single-number monitor's first promotion has to beat."""


@dataclass(frozen=True)
class MeasuredStart(TrackerStart):
    """The held-out reading of the weights training starts from, measured by the same evaluator as
    every later eval. A run that never really beats it keeps it as its accepted best."""

    sample: HeldOutSample
    step: int = 0

    def anchor(self) -> PlateauAnchor:
        return AnchoredBest(self.sample)

    def metric_states(self) -> dict[HeldOutMetric, _MetricPlateauState]:
        return {
            name: _MetricPlateauState(best=metric, patience_anchor_step=self.step)
            for name, metric in self.sample.metric_samples()
        }

    def accepted_mean(self) -> float:
        return self.sample.mean


@dataclass(frozen=True)
class CurriculumStart(TrackerStart):
    """No measurable start: the tracked metric only means something once curriculum difficulty
    fully unlocks, and the tracker restores no weights."""

    step: int = 0

    def anchor(self) -> PlateauAnchor:
        return CurriculumUnanchored()

    def metric_states(self) -> dict[HeldOutMetric, _MetricPlateauState]:
        return {}

    def accepted_mean(self) -> float:
        return math.inf


@dataclass
class PlateauTracker:
    """Single owner of multi-metric held-out plateau judgement and non-regression checkpoint
    promotion across all training stages.

    `start` is required: the tracker's first eval is judged against the weights training started
    from (`MeasuredStart`), never promoted for being first. Only a curriculum-gated tracker
    starts `CurriculumStart` (unanchored until full difficulty).

    Every tracked metric (the primary `HeldOutSample` plus any attached `companions`) maintains
    its own paired/Welch plateau state:
      - Joint stopping: `out_of_patience` fires ONLY once EVERY tracked metric in the eval has
        exhausted patience (`gain.real` on ANY companion keeps training alive).
      - Simultaneous non-regression promotion: `promotes_best` replaces the accepted best iff at least
        one comparable metric genuinely improved (`gain.real`) over the currently promoted bundle
        AND zero comparable metrics significantly regressed (`significant_regression()`).
    With `companions=()`, behaviour matches single-metric `PlateauTracker` identically.
    """

    min_steps: int
    start: TrackerStart
    anchor: PlateauAnchor = field(init=False)
    best_step: int = field(init=False)
    _patience_anchor_step: int = field(init=False, repr=False)
    improvement_gap: int = field(default=0, init=False)
    observations: int = field(default=0, init=False)
    _metrics: dict[HeldOutMetric, _MetricPlateauState] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.anchor = self.start.anchor()
        self.best_step = self.start.step
        self._patience_anchor_step = self.start.step
        self._metrics = self.start.metric_states()

    @property
    def patience(self) -> int:
        return max(self.min_steps, self.improvement_gap)

    def observe(self, observation: HeldOutObservation, *, step: int) -> PlateauReading:
        return observation.apply_to_plateau(self, step=step)

    @staticmethod
    def _bottleneck_outcome(outcomes: Sequence[tuple[HeldOutMetric, _MetricStepOutcome]]) -> _MetricStepOutcome:
        """Pick the metric keeping training alive longest (smallest `steps_since_best - patience`)."""
        return min(
            (out for _, out in outcomes),
            key=lambda out: (out.out_of_patience, out.steps_since_best - out.patience),
        )

    def _record_reading(
        self,
        outcomes: Sequence[tuple[HeldOutMetric, _MetricStepOutcome]],
        *,
        best_mean: float,
        promotes_best: bool,
        regressed_metrics: tuple[HeldOutMetric, ...] = (),
    ) -> PlateauReading:
        primary_outcome = outcomes[0][1]
        improved_metrics = tuple(name for name, out in outcomes if out.improved)
        active_metrics = tuple(name for name, out in outcomes if not out.out_of_patience)
        metric_gains = tuple((name, out.gain) for name, out in outcomes)
        bottleneck = self._bottleneck_outcome(outcomes)
        reading = PlateauReading(
            improved=bool(improved_metrics),
            gain=primary_outcome.gain,
            best_mean=best_mean,
            steps_since_best=bottleneck.steps_since_best,
            patience=bottleneck.patience,
            promotes_best=promotes_best,
            active_metrics=active_metrics,
            improved_metrics=improved_metrics,
            regressed_metrics=regressed_metrics,
            metric_gains=metric_gains,
        )
        return reading

    def observe_eligible(self, sample: HeldOutSample, *, step: int) -> PlateauReading:
        self.observations += 1
        outcomes: list[tuple[HeldOutMetric, _MetricStepOutcome]] = []
        for name, metric_sample in sample.metric_samples():
            state = self._metrics.setdefault(name, _MetricPlateauState())
            outcomes.append((name, state.observe_eligible(metric_sample, step=step, min_steps=self.min_steps)))

        promotes_best, regressed = self.anchor.judge(sample)
        if promotes_best:
            self.improvement_gap = step - self._patience_anchor_step
            self.anchor = AnchoredBest(sample)
            self.best_step = step
            self._patience_anchor_step = step

        return self._record_reading(
            outcomes,
            best_mean=self.anchor.best_mean(sample),
            promotes_best=promotes_best,
            regressed_metrics=regressed,
        )

    def observe_vetoed(self, sample: HeldOutSample, *, step: int) -> PlateauReading:
        self.observations += 1
        outcomes: list[tuple[HeldOutMetric, _MetricStepOutcome]] = []
        for name, metric_sample in sample.metric_samples():
            state = self._metrics.setdefault(name, _MetricPlateauState())
            outcomes.append((name, state.observe_vetoed(metric_sample, step=step, min_steps=self.min_steps)))
        self._patience_anchor_step = self.anchor.patience_anchor_after_veto(self._patience_anchor_step, step=step)
        return self._record_reading(
            outcomes,
            best_mean=self.anchor.best_mean(sample),
            promotes_best=False,
        )

    def observe_curriculum_acquiring(self, sample: HeldOutSample, *, step: int) -> PlateauReading:
        """Hold plateau patience open and clear any pre-unlock baseline until full difficulty unlocks."""
        self.observations += 1
        self.anchor = CurriculumUnanchored()
        self.best_step = 0
        self._patience_anchor_step = step
        self.improvement_gap = 0
        self._metrics.clear()
        reading = PlateauReading(
            improved=False,
            gain=PairedGain(0.0, 0.0),
            best_mean=sample.mean,
            steps_since_best=0,
            patience=self.patience,
            promotes_best=False,
            active_metrics=tuple(name for name, _ in sample.metric_samples()),
        )
        return reading

    def reset_patience_for_decay(self, *, step: int) -> None:
        """Reset patience window across all tracked metrics after an LR decay while preserving the accepted best."""
        self._patience_anchor_step = step
        self.improvement_gap = 0
        for state in self._metrics.values():
            state.reset_patience_for_decay(step=step)


    def state_summary(self) -> tuple[int, int]:
        """Return `(best_step, observations)` for downstream checkpoint and telemetry reporting."""
        return (self.best_step, self.observations)

@dataclass
class PlateauLrDecayState:
    """WSD-style plateau LR decay controller shared across plateau-stopped stages.

    On `out_of_patience`, scales LR by `decay_factor` up to `max_decays` times and resets
    the tracker's patience window so the lower-LR phase can polish from the best weights
    before declaring final convergence.
    """

    decay_factor: float = math.exp(-1.0)
    max_decays: int = 2
    decays_used: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.decays_used <= self.max_decays:
            raise ValueError(f"decays_used must be in [0, {self.max_decays}], got {self.decays_used}")

    @property
    def lr_scale(self) -> float:
        """The LR multiplier the decays taken so far imply: the decay half of the schedule's state; `LrScheduleState` pairs it with the online scale."""
        return self.decay_factor**self.decays_used

    def step_on_plateau(self, tracker: PlateauTracker, *, step: int) -> bool:
        """Decay LR and reset tracker patience if decays remain; return True if decayed."""
        if self.decays_used >= self.max_decays:
            return False
        self.decays_used += 1
        tracker.reset_patience_for_decay(step=step)
        return True


class PlateauStepSource(ABC):
    """The optimizer steps of a run that only a held-out plateau ends: they run until the monitor
    says stop. Past the eval deadline with no held-out eval observed, nothing could ever stop them,
    so they fail loud instead of training forever."""

    _ended: bool = False

    @property
    def plateau_stopped(self) -> bool:
        """The held-out plateau (or whatever else the source owns, such as mastery) has ended the run."""
        return self._ended

    def end_run(self) -> None:
        """No more steps: the next `steps()` turn returns."""
        self._ended = True

    @property
    @abstractmethod
    def plateau_evals(self) -> int:
        """Held-out evals observed so far."""

    @property
    def plateau_start_step(self) -> int:
        """0-indexed step at which this plateau source took over (0 at run start)."""
        return 0

    @property
    @abstractmethod
    def plateau_eval_deadline(self) -> int:
        """The steps from `plateau_start_step` by which a held-out eval must have run if any ever
        will: one pass, or the first scheduled eval when that comes later."""

    def admits_step(self, step: int) -> bool:
        """Return whether 0-indexed `step` may run; raises once past the eval deadline with zero evals."""
        if self.plateau_stopped:
            return False
        elapsed = step - self.plateau_start_step
        if elapsed >= self.plateau_eval_deadline and self.plateau_evals == 0:
            raise RuntimeError(
                f"{type(self).__name__}: step {step} reached the eval deadline "
                f"({self.plateau_start_step + self.plateau_eval_deadline}) "
                "and no held-out eval has run; the plateau stop policy needs held-out windows and a positive "
                "eval cadence"
            )
        return True

    def steps(self) -> Iterator[int]:
        for step in itertools.count():
            if not self.admits_step(step):
                return
            yield step

