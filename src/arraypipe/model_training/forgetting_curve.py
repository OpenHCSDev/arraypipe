"""The FSRS-4.5 power-law forgetting curve, torch-free: one owner for its shape and what it calls stable.

`R(t) = (1 + FACTOR * t / S) ** DECAY`. FSRS defines a memory's stability `S` as the interval at which
recall has fallen to `R(S) = (1 + FACTOR) ** DECAY = 0.9` exactly; `STABLE_RECALL` is that value, read
off the curve, so "mastered" anywhere means recalled as well as FSRS calls a memory stable.
"""
from __future__ import annotations

FACTOR: float = 19.0 / 81.0
DECAY: float = -0.5
#: Recall at `t = S`: `(100 / 81) ** -0.5 = 9 / 10`.
STABLE_RECALL: float = (1.0 + FACTOR) ** DECAY

#: AdamW momentum and variance coefficients (the `torch.optim.AdamW` defaults): an exponential
#: forgetting rate of `1 - STABLE_RECALL` for the first moment and its cube for the second.
DEFAULT_ADAMW_BETA1: float = STABLE_RECALL
DEFAULT_ADAMW_BETA2: float = 1.0 - (1.0 - STABLE_RECALL) ** 3
