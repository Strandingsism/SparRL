"""Built-in algorithm plugins (auto-registered on import)."""

from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.algos.opd import (
    LocalModelTeacherScorer,
    OPDAdvantage,
    OPDLoss,
    TeacherLogprobEnricher,
    TeacherScorer,
    build_opd,
)
from sparrl.plugins.algos.ppo_clip import PPOClipLoss, build_dapo, build_grpo_clip
from sparrl.plugins.algos.score_centering import (
    ScoreCenteringLoss,
    build_score_centering_grpo,
    topk_log_probs_from_logits,
)
from sparrl.plugins.algos.sft import NullAdvantage, SFTCrossEntropyLoss, build_sft

__all__ = [
    "GRPOAdvantage",
    "LocalModelTeacherScorer",
    "NullAdvantage",
    "OPDAdvantage",
    "OPDLoss",
    "PPOClipLoss",
    "SFTCrossEntropyLoss",
    "ScoreCenteringLoss",
    "TeacherLogprobEnricher",
    "TeacherScorer",
    "build_dapo",
    "build_grpo_clip",
    "build_opd",
    "build_score_centering_grpo",
    "build_sft",
    "topk_log_probs_from_logits",
]
