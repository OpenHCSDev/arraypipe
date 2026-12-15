"""Backend-agnostic learning-rate schedule policies, Adam warmup sizing, and schedule state."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
import math

from metaclass_registry.declared_family import DeclaredFamily

#: AdamW momentum and variance coefficients (the standard AdamW defaults).
from arraypipe.model_training.forgetting_curve import (
    DEFAULT_ADAMW_BETA1,
    DEFAULT_ADAMW_BETA2,
)


class LrSchedulePolicy(DeclaredFamily, affix="LrSchedule", declared_name=None):
    """Nominal learning-rate schedule policy shared across training stages."""

    @abstractmethod
    def factor(self, step: int) -> float:
        """Return multiplicative LR factor at 0-based optimizer `step`."""


def adam_warmup_steps(
    horizon_steps: int,
    *,
    beta1: float = DEFAULT_ADAMW_BETA1,
    beta2: float = DEFAULT_ADAMW_BETA2,
) -> int:
    """Derive LR warmup steps from Adam's momentum (`1/(1-beta1)`) and variance
    (`sqrt(2/(1-beta2))`) time constants, bounded to at most one quarter of `horizon_steps`."""
    horizon = max(1, int(horizon_steps))
    optimizer_warmup = max(
        math.ceil(1.0 / max(1e-3, 1.0 - float(beta1))),
        math.ceil(math.sqrt(2.0 / max(1e-4, 1.0 - float(beta2)))),
    )
    return min(optimizer_warmup, max(1, horizon // 4)) if horizon >= 4 else 1


def adam_warmup_fraction(
    horizon_steps: int,
    *,
    beta1: float = DEFAULT_ADAMW_BETA1,
    beta2: float = DEFAULT_ADAMW_BETA2,
) -> float:
    """Warmup share `adam_warmup_steps(horizon_steps) / horizon_steps` for `WarmupLrSchedule`."""
    horizon = max(1, int(horizon_steps))
    return float(adam_warmup_steps(horizon, beta1=beta1, beta2=beta2)) / float(horizon)


@dataclass
class ConstantLrSchedule(LrSchedulePolicy, declared_name="constant"):
    """Constant multiplicative LR factor across all optimizer steps."""

    value: float = 1.0

    def factor(self, step: int) -> float:
        del step
        return self.value


@dataclass
class WarmupLrSchedule(LrSchedulePolicy, declared_name=None):
    """A schedule that ramps linearly over the first `warmup` share of `steps` optimizer steps."""

    steps: int
    warmup: float = 0.0

    @property
    def ramp(self) -> int:
        return max(1, round(self.warmup * self.steps))

    def warmed(self, step: int) -> float:
        """The ramp's share at `step`: `(step + 1) / ramp` during warmup, then 1."""
        return min(1.0, (step + 1) / self.ramp)

    def _post_warmup_factor(self, step: int) -> float:
        """Multiplicative LR factor once `step >= self.ramp` (default: hold peak rate `1.0`)."""
        del step
        return 1.0

    def factor(self, step: int) -> float:
        if step < self.ramp:
            return self.warmed(step)
        return self._post_warmup_factor(step)


@dataclass
class CosineLrSchedule(WarmupLrSchedule, declared_name="cosine"):
    """Fixed-horizon linear warmup followed by cosine decay to `floor` over `steps`."""

    floor: float = 0.0

    def _post_warmup_factor(self, step: int) -> float:
        cosine = 0.5 * (
            1 + math.cos(math.pi * (step - self.ramp) / max(1, self.steps - self.ramp))
        )
        return self.floor + (1 - self.floor) * cosine


@dataclass
class WarmupPeakLrSchedule(WarmupLrSchedule, declared_name="warmup_peak"):
    """Linear warmup, then hold the peak rate until plateau decay or early stopping ends the run."""


@dataclass(frozen=True)
class LrScheduleState:
    """Where a run's LR schedule stands: plateau decays taken and the online trust-region scale.

    The two numbers are the whole schedule (`multiplier = decay_factor**decays_used * adaptive_scale`).
    """

    decays_used: int
    adaptive_scale: float

    def __post_init__(self) -> None:
        if self.decays_used < 0:
            raise ValueError(f"decays_used must be >= 0, got {self.decays_used}")
        if not self.adaptive_scale > 0.0:
            raise ValueError(f"adaptive_scale must be > 0, got {self.adaptive_scale}")

    def multiplier(self, decay_factor: float) -> float:
        """Effective LR multiplier combining plateau decays and the online adaptive scale."""
        return (decay_factor**self.decays_used) * self.adaptive_scale

    @classmethod
    def fresh(cls) -> LrScheduleState:
        return cls(decays_used=0, adaptive_scale=1.0)
