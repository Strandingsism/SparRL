"""Offline Supervised Fine-Tuning (SFT) cross-entropy algorithm plugin."""

from __future__ import annotations

import math

import numpy as np
import torch

from sparrl.core.types import LossOutput, RolloutRecord, SequenceBatch
from sparrl.plugins.algos.score_centering import topk_log_probs_from_logits
from sparrl.plugins.base import (
    ALGO_REGISTRY,
    AdvantageEstimator,
    AlgorithmPlugin,
    DataRequirements,
    PolicyLoss,
)


class NullAdvantage(AdvantageEstimator):
    """Constant unit advantage placeholder for offline supervised training."""

    def compute(self, records: list[RolloutRecord]) -> list[float | np.ndarray]:
        return [1.0 for _ in records]


class SFTCrossEntropyLoss(PolicyLoss):
    """Token-level negative log-likelihood loss reusing chunked log-softmax gather."""

    def __init__(self, chunk_size: int = 1024) -> None:
        self.chunk_size = chunk_size

    def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
        logp = topk_log_probs_from_logits(
            logits,
            batch.active_target_ids.long().unsqueeze(-1),
            chunk_size=self.chunk_size,
        ).squeeze(-1)
        loss = -logp.mean()
        nll = float(loss.detach().item())
        ppl = math.exp(min(nll, 20.0))
        return LossOutput(loss=loss, metrics={"sft_nll": nll, "sft_ppl": ppl})


def build_sft(chunk_size: int = 1024) -> AlgorithmPlugin:
    return AlgorithmPlugin(
        name="sft",
        data_requirements=DataRequirements(
            requires_online_rollout=False,
            require_sampling_logprobs=False,
            required_rollout_extras=(),
            required_train_extras=(),
        ),
        advantage_estimator=NullAdvantage(),
        policy_loss=SFTCrossEntropyLoss(chunk_size=chunk_size),
    )


ALGO_REGISTRY.register("sft", build_sft())
