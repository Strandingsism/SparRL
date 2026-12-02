"""On-Policy Distillation (OPD) plugin with TeacherScorer and RecordEnricher."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import threading

import numpy as np
import torch

from sparrl.core.types import LossOutput, RolloutRecord, SequenceBatch, SequencePacker
from sparrl.plugins.algos.score_centering import topk_log_probs_from_logits
from sparrl.plugins.base import (
    ALGO_REGISTRY,
    AdvantageEstimator,
    AlgorithmPlugin,
    DataRequirements,
    ModelAdapter,
    PolicyLoss,
    RecordEnricher,
)


class TeacherScorer(ABC):
    """Abstract async scorer returning teacher next-token logprobs aligned to active tokens."""

    @abstractmethod
    async def score_logprobs(self, records: list[RolloutRecord]) -> list[np.ndarray]:
        """Return one float32 [R] teacher log-probability array per RolloutRecord."""


class LocalModelTeacherScorer(TeacherScorer):
    """Frozen local ModelAdapter teacher scorer using SequencePacker + chunked log-softmax."""

    def __init__(
        self,
        model_adapter: ModelAdapter,
        device: torch.device | str = "cpu",
        chunk_size: int = 1024,
    ) -> None:
        self.model_adapter = model_adapter
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self._lock = threading.Lock()
        self.model_adapter.train(False)
        for p in self.model_adapter.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _score_sync(self, records: list[RolloutRecord]) -> list[np.ndarray]:
        with self._lock:
            self.model_adapter.train(False)
            batch = SequencePacker.pack(records, device=self.device)
            hidden = self.model_adapter.forward_hidden(
                input_ids=batch.input_ids,
                position_ids=batch.position_ids,
                cu_seqlens=batch.cu_seqlens,
            )
            active_hidden = hidden.index_select(0, batch.active_indices)
            logits = self.model_adapter.compute_logits(active_hidden)
            all_lp = (
                topk_log_probs_from_logits(
                    logits,
                    batch.active_target_ids.long().unsqueeze(-1),
                    chunk_size=self.chunk_size,
                )
                .squeeze(-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )

        out: list[np.ndarray] = []
        offset = 0
        for rec in records:
            active_len = sum(1 for m in rec.loss_mask[1:] if m == 1)
            out.append(all_lp[offset : offset + active_len].copy())
            offset += active_len
        return out

    async def score_logprobs(self, records: list[RolloutRecord]) -> list[np.ndarray]:
        if not records:
            return []
        return await asyncio.to_thread(self._score_sync, records)


class TeacherLogprobEnricher(RecordEnricher):
    """Populates rec.extras['teacher_logprobs'] using a pluggable TeacherScorer."""

    def __init__(self, teacher_scorer: TeacherScorer) -> None:
        self.teacher_scorer = teacher_scorer

    async def enrich(self, records: list[RolloutRecord]) -> None:
        if not records:
            return
        teacher_lps = await self.teacher_scorer.score_logprobs(records)
        if len(teacher_lps) != len(records):
            raise RuntimeError(
                f"TeacherScorer returned {len(teacher_lps)} arrays for {len(records)} records"
            )
        for rec, lp in zip(records, teacher_lps, strict=True):
            rec.extras["teacher_logprobs"] = np.asarray(lp, dtype=np.float32)


class OPDAdvantage(AdvantageEstimator):
    """Per-token reverse-KL distillation advantage: A_t = log pi_teacher(y_t) - log pi_student(y_t)."""

    def compute(self, records: list[RolloutRecord]) -> list[float | np.ndarray]:
        advantages: list[float | np.ndarray] = []
        for rec in records:
            if rec.sampling_logprobs is None:
                raise ValueError(
                    f"OPDAdvantage requires sampling_logprobs on rollout '{rec.rollout_id}'"
                )
            if "teacher_logprobs" not in rec.extras:
                raise KeyError(
                    f"OPDAdvantage requires 'teacher_logprobs' extra on rollout '{rec.rollout_id}'"
                )
            t_lp = np.asarray(rec.extras["teacher_logprobs"], dtype=np.float32)
            s_lp = np.asarray(rec.sampling_logprobs, dtype=np.float32)
            if t_lp.shape != s_lp.shape:
                raise ValueError(
                    f"teacher_logprobs shape {t_lp.shape} != sampling_logprobs shape {s_lp.shape}"
                )
            advantages.append((t_lp - s_lp).astype(np.float32, copy=False))
        return advantages


class OPDLoss(PolicyLoss):
    """Per-token on-policy distillation policy-gradient loss."""

    def __init__(
        self,
        tis_clip: float | None = None,
        chunk_size: int = 1024,
    ) -> None:
        if tis_clip is not None and tis_clip <= 0.0:
            raise ValueError(f"tis_clip must be > 0 or None, got {tis_clip}")
        self.tis_clip = tis_clip
        self.chunk_size = chunk_size

    def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
        if "teacher_logprobs" not in batch.active_extras:
            raise KeyError("OPDLoss requires 'teacher_logprobs' in batch.active_extras")
        if batch.active_sampling_logprobs is None:
            raise ValueError("OPDLoss requires batch.active_sampling_logprobs")

        student_logp = topk_log_probs_from_logits(
            logits, batch.active_target_ids.long().unsqueeze(-1), chunk_size=self.chunk_size
        ).squeeze(-1)
        advantages = batch.active_advantages.detach().float()

        if self.tis_clip is not None:
            sampling_logp = batch.active_sampling_logprobs.detach().float()
            weight = (
                (student_logp.detach() - sampling_logp)
                .clamp(min=-20.0, max=20.0)
                .exp()
                .clamp(max=self.tis_clip)
            )
        else:
            weight = torch.ones_like(advantages)

        loss = -(weight * advantages * student_logp).mean()
        with torch.no_grad():
            teacher_lp = batch.active_extras["teacher_logprobs"].detach().float()
            metrics = {
                "opd_adv_mean": float(advantages.mean().item()),
                "opd_student_lp_mean": float(student_logp.detach().mean().item()),
                "opd_teacher_lp_mean": float(teacher_lp.mean().item()),
            }
        return LossOutput(loss=loss, metrics=metrics)


def build_opd(
    teacher_scorer: TeacherScorer | None = None,
    tis_clip: float | None = None,
    chunk_size: int = 1024,
) -> AlgorithmPlugin:
    enricher = TeacherLogprobEnricher(teacher_scorer) if teacher_scorer is not None else None
    return AlgorithmPlugin(
        name="opd",
        data_requirements=DataRequirements(
            requires_online_rollout=True,
            require_sampling_logprobs=True,
            required_rollout_extras=(),
            required_train_extras=("teacher_logprobs",),
        ),
        record_enricher=enricher,
        advantage_estimator=OPDAdvantage(),
        policy_loss=OPDLoss(tis_clip=tis_clip, chunk_size=chunk_size),
    )


ALGO_REGISTRY.register("opd", build_opd())
