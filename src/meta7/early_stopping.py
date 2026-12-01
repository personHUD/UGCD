"""Loss-scale-aware early stopping."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EarlyStopUpdate:
    improved: bool
    should_stop: bool
    wait: int
    best: float
    required_improvement: float


class ScaleAwareEarlyStopping:
    """Minimize a metric using relative improvement and optional absolute floor."""

    def __init__(self, patience: int, relative_delta: float = 1e-4,
                 absolute_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if relative_delta < 0 or absolute_delta < 0:
            raise ValueError("early-stop deltas must be non-negative")
        self.patience = patience
        self.relative_delta = relative_delta
        self.absolute_delta = absolute_delta
        self.best = math.inf
        self.wait = 0

    def update(self, value: float) -> EarlyStopUpdate:
        value = float(value)
        required = 0.0
        improved = False
        if math.isfinite(value):
            if math.isinf(self.best):
                improved = True
            else:
                required = max(self.absolute_delta,
                               abs(self.best) * self.relative_delta)
                improved = value < self.best - required
        if improved:
            self.best = value
            self.wait = 0
        else:
            self.wait += 1
        return EarlyStopUpdate(improved, self.wait >= self.patience,
                               self.wait, self.best, required)
