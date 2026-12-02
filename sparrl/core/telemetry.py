"""Generic step-level telemetry structures."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StepMetrics:
    """First-class metrics emitted per learner update step."""

    step: int
    policy_version_before: int
    policy_version_after: int
    num_rollouts: int
    num_active_tokens: int
    loss: float
    mean_reward: float
    min_advantage: float
    max_advantage: float
    zero_staleness_logprob_abs_diff_mean: float | None
    zero_staleness_logprob_abs_diff_max: float | None
    param_delta_norm: float
    grad_norm: float
    algo_metrics: dict[str, float] = field(default_factory=dict)
    mean_turns: float = 1.0
    max_staleness_observed: int | None = None
    dropped_stale_groups: int = 0
    preempted_resumes: int = 0
