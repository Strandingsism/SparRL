"""GRPO group-relative advantage estimator plugin."""

from __future__ import annotations

import math

import numpy as np

from sparrl.core.types import RolloutRecord
from sparrl.plugins.base import AdvantageEstimator


class GRPOAdvantage(AdvantageEstimator):
    """Group-relative advantage estimator with optional std normalization.

    With normalize_std=False (default for Score Centering), computes group-centered
    rewards A_i = r_i - mean(r). With normalize_std=True, divides by group std + eps.
    """

    def __init__(self, normalize_std: bool = False, eps: float = 1e-6) -> None:
        self.normalize_std = normalize_std
        self.eps = eps

    def compute(self, records: list[RolloutRecord]) -> list[float | np.ndarray]:
        if not records:
            return []
        rewards = [float(r.reward) for r in records]
        mean_r = sum(rewards) / len(rewards)
        centered = [r - mean_r for r in rewards]
        if not self.normalize_std:
            return centered
        var = sum(c * c for c in centered) / len(centered)
        std = math.sqrt(var)
        if std < self.eps:
            return [0.0 for _ in rewards]
        denom = std + self.eps
        return [c / denom for c in centered]
