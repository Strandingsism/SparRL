"""PPO-Clip / GRPO-Clip / DAPO clipped surrogate policy loss plugin."""

from __future__ import annotations

import torch

from sparrl.core.types import LossOutput, SequenceBatch
from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.algos.score_centering import topk_log_probs_from_logits
from sparrl.plugins.base import (
    ALGO_REGISTRY,
    AlgorithmPlugin,
    DataRequirements,
    PolicyLoss,
)


class PPOClipLoss(PolicyLoss):
    """Clipped surrogate / TIS policy loss supporting GRPO-Clip, DAPO, and single-step TIS.

    Behavior modes:
    - When batch.active_extras contains 'model_logprobs' (distinct from sampler logprobs):
      clips the trainer-vs-model ratio in [1 - clip_low, 1 + clip_high] and, if tis_clip is
      set, multiplies by detached TIS weights exp(model_lp - sampling_lp).clamp(max=tis_clip)
      without double-counting the same ratio.
    - Default single-step path (only sampling_logprobs present):
      * tis_clip is None: standard PPO/DAPO clipped surrogate against sampling_logprobs.
      * tis_clip is not None: single-step TIS objective
        -sg(min(exp(train_lp - sampling_lp), tis_clip)) * adv * train_lp,
        which equals the two-stage TIS + PPO-Clip gradient at pi_old = sg(pi_theta).
    """

    def __init__(
        self,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        tis_clip: float | None = None,
        chunk_size: int = 1024,
    ) -> None:
        if clip_low < 0.0 or clip_high < 0.0:
            raise ValueError(
                f"clip_low and clip_high must be >= 0, got ({clip_low}, {clip_high})"
            )
        if tis_clip is not None and tis_clip <= 0.0:
            raise ValueError(f"tis_clip must be > 0 or None, got {tis_clip}")
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.tis_clip = tis_clip
        self.chunk_size = chunk_size

    def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
        if batch.active_sampling_logprobs is None:
            raise ValueError("PPOClipLoss requires batch.active_sampling_logprobs")

        target_ids = batch.active_target_ids.long()
        train_logp = topk_log_probs_from_logits(
            logits, target_ids.unsqueeze(-1), chunk_size=self.chunk_size
        ).squeeze(-1)
        sampling_logp = batch.active_sampling_logprobs.detach().float()
        advantages = batch.active_advantages.detach().float()

        # Default single-step TIS path when only sampling_logprobs is provided and tis_clip is set.
        if "model_logprobs" not in batch.active_extras and self.tis_clip is not None:
            with torch.no_grad():
                raw_ratio = (train_logp.detach() - sampling_logp).clamp(
                    min=-20.0, max=20.0
                ).exp()
                tis_w = raw_ratio.clamp(max=self.tis_clip)
                clipped_mask = raw_ratio > self.tis_clip
                approx_kl = (sampling_logp - train_logp.detach()).mean()
            loss = -(tis_w * advantages * train_logp).mean()
            return LossOutput(
                loss=loss,
                metrics={
                    "ppo_clip_frac": float(clipped_mask.float().mean().item()),
                    "ppo_ratio_mean": float(raw_ratio.mean().item()),
                    "ppo_approx_kl": float(approx_kl.item()),
                    "ppo_tis_weight_mean": float(tis_w.mean().item()),
                },
            )

        if "model_logprobs" in batch.active_extras:
            behavior_logp = batch.active_extras["model_logprobs"].detach().float()
            if self.tis_clip is not None:
                tis_w = (
                    (behavior_logp - sampling_logp)
                    .clamp(min=-20.0, max=20.0)
                    .exp()
                    .clamp(max=self.tis_clip)
                    .detach()
                )
            else:
                tis_w = torch.ones_like(behavior_logp)
        else:
            behavior_logp = sampling_logp
            tis_w = torch.ones_like(behavior_logp)

        lower_bound = max(0.0, 1.0 - self.clip_low)
        upper_bound = 1.0 + self.clip_high
        log_ratio = (train_logp - behavior_logp).clamp(min=-20.0, max=20.0)
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(min=lower_bound, max=upper_bound)

        unclipped_obj = ratio * advantages
        clipped_obj = clipped_ratio * advantages
        per_token_loss = -tis_w * torch.minimum(unclipped_obj, clipped_obj)
        loss = per_token_loss.mean()

        with torch.no_grad():
            clipped_mask = (ratio < lower_bound) | (ratio > upper_bound)
            approx_kl = (behavior_logp - train_logp.detach()).mean()
            metrics = {
                "ppo_clip_frac": float(clipped_mask.float().mean().item()),
                "ppo_ratio_mean": float(ratio.mean().item()),
                "ppo_approx_kl": float(approx_kl.item()),
                "ppo_tis_weight_mean": float(tis_w.mean().item()),
            }
        return LossOutput(loss=loss, metrics=metrics)


def build_grpo_clip(
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    tis_clip: float | None = None,
    normalize_std: bool = True,
    chunk_size: int = 1024,
) -> AlgorithmPlugin:
    return AlgorithmPlugin(
        name="grpo_clip",
        data_requirements=DataRequirements(
            requires_online_rollout=True,
            require_sampling_logprobs=True,
            required_rollout_extras=(),
            required_train_extras=(),
        ),
        advantage_estimator=GRPOAdvantage(normalize_std=normalize_std),
        policy_loss=PPOClipLoss(
            clip_low=clip_low,
            clip_high=clip_high,
            tis_clip=tis_clip,
            chunk_size=chunk_size,
        ),
    )


def build_dapo(
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_clip: float | None = None,
    chunk_size: int = 1024,
) -> AlgorithmPlugin:
    return AlgorithmPlugin(
        name="dapo",
        data_requirements=DataRequirements(
            requires_online_rollout=True,
            require_sampling_logprobs=True,
            required_rollout_extras=(),
            required_train_extras=(),
        ),
        advantage_estimator=GRPOAdvantage(normalize_std=False),
        policy_loss=PPOClipLoss(
            clip_low=clip_low,
            clip_high=clip_high,
            tis_clip=tis_clip,
            chunk_size=chunk_size,
        ),
    )


ALGO_REGISTRY.register("grpo_clip", build_grpo_clip())
ALGO_REGISTRY.register("dapo", build_dapo())
