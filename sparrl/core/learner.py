"""Generic Learner training loop and atomic safetensors weight publisher."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from sparrl.core.client import RolloutClient
from sparrl.core.store import RolloutStore
from sparrl.core.telemetry import StepMetrics
from sparrl.core.types import SequenceBatch, SequencePacker
from sparrl.plugins.base import AlgorithmPlugin, ModelAdapter
from sparrl.protocol.tito import PauseMode, WeightSyncReport


@dataclass
class LearnerConfig:
    """Generic optimization and numerical-parity settings for Learner."""

    learning_rate: float = 1e-4
    optimizer_type: str = "sgd"  # "sgd" (zero momentum memory) or "adamw"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    logprob_diag_chunk_size: int = 1024
    track_param_delta: bool = True


class SafetensorsWeightPublisher:
    """Atomically exports updated weights as .safetensors and syncs the inference gateway."""

    def __init__(self, export_dir: str | Path) -> None:
        self.export_dir = Path(export_dir).resolve()
        self.export_dir.mkdir(parents=True, exist_ok=True)

    async def sync_exported(
        self,
        exported_path: Path,
        client: RolloutClient,
        target_version: int,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> WeightSyncReport:
        resolved_uri = str(Path(exported_path).resolve())
        if resume:
            report = await client.sync_weights(
                target_version=target_version,
                source_uri=resolved_uri,
                pause_mode=pause_mode,
                preempt_waiting=preempt_waiting,
            )
            if (
                not report.ok
                or report.global_version != target_version
                or report.staged_policy_version is not None
                or report.dispatch_locked
            ):
                raise RuntimeError(
                    f"Weight sync to version {target_version} failed: {report}"
                )
        else:
            report = await client.sync_weights(
                target_version=target_version,
                source_uri=resolved_uri,
                pause_mode=pause_mode,
                preempt_waiting=preempt_waiting,
                resume=False,
            )
            if (
                not report.ok
                or report.staged_policy_version != target_version
                or not report.dispatch_locked
            ):
                raise RuntimeError(
                    f"Staged weight sync to version {target_version} failed: {report}"
                )
        return report

    async def publish(
        self,
        model_adapter: ModelAdapter,
        client: RolloutClient,
        target_version: int,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> tuple[Path, WeightSyncReport]:
        out_path = self.export_dir / f"weights_v{target_version}.safetensors"
        exported = model_adapter.export_safetensors(out_path)
        report = await self.sync_exported(
            exported_path=exported,
            client=client,
            target_version=target_version,
            pause_mode=pause_mode,
            preempt_waiting=preempt_waiting,
            resume=resume,
        )
        return exported, report


class Learner:
    """Model- and algorithm-agnostic single-process Learner step executor."""

    def __init__(
        self,
        model_adapter: ModelAdapter,
        algorithm: AlgorithmPlugin,
        store: RolloutStore,
        device: torch.device | str,
        config: LearnerConfig | None = None,
        initial_policy_version: int = 0,
    ) -> None:
        self.model_adapter = model_adapter
        self.algorithm = algorithm
        self.store = store
        self.device = torch.device(device)
        self.config = config or LearnerConfig()
        self.policy_version = initial_policy_version
        self.global_step = 0

        params = [p for p in self.model_adapter.parameters() if p.requires_grad]
        if self.config.optimizer_type == "sgd":
            self.optimizer: torch.optim.Optimizer = torch.optim.SGD(
                params,
                lr=self.config.learning_rate,
                momentum=0.0,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer_type == "adamw":
            self.optimizer = torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer_type '{self.config.optimizer_type}', expected 'sgd' or 'adamw'"
            )

    @staticmethod
    @torch.no_grad()
    def _compute_sampled_logprobs_chunked(
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """Compute full-vocab log_softmax(logits).gather(target_ids) in bounded FP32 chunks."""
        n = logits.shape[0]
        out = torch.empty((n,), dtype=torch.float32, device=logits.device)
        step = chunk_size if chunk_size > 0 else max(n, 1)
        for start in range(0, n, step):
            end = min(start + step, n)
            log_p = F.log_softmax(logits[start:end].float(), dim=-1)
            out[start:end] = log_p.gather(-1, target_ids[start:end].unsqueeze(-1)).squeeze(-1)
        return out

    def train_step(self, rollout_refs: Sequence[str]) -> StepMetrics:
        """Fetch payloads by ref, check pre-update numerical parity, run backward + step."""
        records = self.store.get_batch(rollout_refs)
        batch: SequenceBatch = SequencePacker.pack(records, device=self.device)
        reqs = self.algorithm.data_requirements
        if reqs.require_sampling_logprobs and batch.active_sampling_logprobs is None:
            raise ValueError(
                f"Algorithm '{self.algorithm.name}' requires sampling_logprobs, "
                "but packed batch has active_sampling_logprobs=None"
            )
        missing_train_extras = [
            k for k in reqs.required_train_extras if k not in batch.active_extras
        ]
        if missing_train_extras:
            raise ValueError(
                f"Algorithm '{self.algorithm.name}' requires train extras "
                f"{missing_train_extras}, got {sorted(batch.active_extras)}"
            )
        version_before = self.policy_version

        self.model_adapter.train(True)
        self.optimizer.zero_grad(set_to_none=True)

        hidden = self.model_adapter.forward_hidden(
            input_ids=batch.input_ids,
            position_ids=batch.position_ids,
            cu_seqlens=batch.cu_seqlens,
        )
        active_hidden = hidden.index_select(0, batch.active_indices)
        logits = self.model_adapter.compute_logits(active_hidden)

        # Pre-update zero-staleness sampler-vs-learner logprob diagnostic (reuses forward logits).
        zero_diff_mean: float | None = None
        zero_diff_max: float | None = None
        if (
            batch.active_sampling_logprobs is not None
            and batch.min_policy_version == version_before
            and batch.max_policy_version == version_before
        ):
            train_lp = self._compute_sampled_logprobs_chunked(
                logits, batch.active_target_ids, self.config.logprob_diag_chunk_size
            )
            abs_diff = (train_lp - batch.active_sampling_logprobs.float()).abs()
            zero_diff_mean = float(abs_diff.mean().item())
            zero_diff_max = float(abs_diff.max().item())

        loss_out = self.algorithm.policy_loss.compute(logits, batch)
        loss_val = float(loss_out.loss.detach().item())
        loss_out.loss.backward()

        trainable_params = [p for p in self.model_adapter.parameters() if p.requires_grad]
        if self.config.max_grad_norm > 0.0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_norm=self.config.max_grad_norm
            )
            grad_norm = float(grad_norm_t.item())
        else:
            sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in trainable_params
                if p.grad is not None
            )
            grad_norm = math.sqrt(sq)

        # Snapshot on CPU to measure exact parameter update norm with zero extra GPU VRAM.
        before_cpu: list[torch.Tensor] | None = (
            [p.detach().cpu().clone() for p in trainable_params]
            if self.config.track_param_delta
            else None
        )

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        param_delta_norm = 0.0
        if before_cpu is not None:
            sq_delta = 0.0
            for p_old, p_new in zip(before_cpu, trainable_params, strict=True):
                diff = p_new.detach().cpu().float() - p_old.float()
                sq_delta += float(diff.pow(2).sum().item())
            param_delta_norm = math.sqrt(sq_delta)

        self.global_step += 1
        self.policy_version += 1

        rewards = [r.reward for r in records]
        advs = batch.active_advantages.detach().float()
        mean_turns = sum(max(len(r.turn_boundaries), 1) for r in records) / len(records)
        max_staleness_obs = (
            version_before - batch.min_policy_version
            if batch.min_policy_version is not None
            else None
        )
        metrics = StepMetrics(
            step=self.global_step,
            policy_version_before=version_before,
            policy_version_after=self.policy_version,
            num_rollouts=len(records),
            num_active_tokens=int(batch.active_indices.shape[0]),
            loss=loss_val,
            mean_reward=sum(rewards) / len(rewards),
            min_advantage=float(advs.min().item()),
            max_advantage=float(advs.max().item()),
            zero_staleness_logprob_abs_diff_mean=zero_diff_mean,
            zero_staleness_logprob_abs_diff_max=zero_diff_max,
            param_delta_norm=param_delta_norm,
            grad_norm=grad_norm,
            algo_metrics=dict(loss_out.metrics),
            mean_turns=mean_turns,
            max_staleness_observed=max_staleness_obs,
        )
        self.store.release(rollout_refs)
        return metrics
