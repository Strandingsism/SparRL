"""Built-in algorithm plugins (auto-registered on import)."""

from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.algos.score_centering import (
    ScoreCenteringLoss,
    build_score_centering_grpo,
    topk_log_probs_from_logits,
)

__all__ = [
    "GRPOAdvantage",
    "ScoreCenteringLoss",
    "build_score_centering_grpo",
    "topk_log_probs_from_logits",
]
