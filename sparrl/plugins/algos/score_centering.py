"""Score Centering loss plugin (arXiv:2609.20807) with chunked top-K log-prob kernel."""

from __future__ import annotations

from collections.abc import Callable
import math

import torch

from sparrl.core.types import LossOutput, SequenceBatch
from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.base import (
    ALGO_REGISTRY,
    AlgorithmPlugin,
    DataRequirements,
    PolicyLoss,
)


class _TopKLogProbsFromLogits(torch.autograd.Function):
    """Exact log_softmax(logits).gather(-1, token_ids) with bounded [chunk_size, V] workspace.

    Only logits, token_ids, and per-row (maxima, denominators) are saved across backward;
    the FP32 softmax probabilities are recomputed per chunk in backward. Duplicate token_ids
    within a row accumulate gradients accurately via scatter_add_.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        n, _ = logits.shape
        step = chunk_size if chunk_size > 0 else max(n, 1)
        output = torch.empty(token_ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denominators = torch.empty((n, 1), device=logits.device, dtype=torch.float32)

        for start in range(0, n, step):
            end = min(start + step, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            row_max = work.max(dim=-1, keepdim=True).values
            targets = work.gather(-1, token_ids[start:end])
            work.sub_(row_max).exp_()
            row_denom = work.sum(dim=-1, keepdim=True)
            output[start:end] = (targets - row_max) - row_denom.log()
            maxima[start:end] = row_max
            denominators[start:end] = row_denom
            del work

        ctx.save_for_backward(logits, token_ids, maxima, denominators)
        ctx.chunk_size = step
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, token_ids, maxima, denominators = ctx.saved_tensors
        n = logits.shape[0]
        step = ctx.chunk_size
        grad_logits = torch.empty_like(logits)

        for start in range(0, n, step):
            end = min(start + step, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            work.sub_(maxima[start:end]).exp_().div_(denominators[start:end])
            grad = grad_output[start:end].float()
            work.mul_(-grad.sum(dim=-1, keepdim=True))
            work.scatter_add_(-1, token_ids[start:end], grad)
            grad_logits[start:end] = work.to(dtype=logits.dtype)
            del work

        return grad_logits, None, None


def topk_log_probs_from_logits(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute full-vocab-normalized log_softmax(logits) gathered at token_ids [N, M]."""
    return _TopKLogProbsFromLogits.apply(logits, token_ids.long(), chunk_size)


def build_is_weight_fn(
    is_mode: str = "none",
    tis_clip: float = 2.0,
    mis_bounds: tuple[float, float] = (0.5, 5.0),
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build detached token-level importance-weighting rule f(p / q)."""
    if is_mode == "none":
        return torch.ones_like
    if is_mode == "tis":
        if tis_clip <= 0.0:
            raise ValueError(f"tis_clip must be > 0, got {tis_clip}")
        return lambda ratio: ratio.clamp(max=tis_clip)
    if is_mode == "mis":
        low, high = mis_bounds
        if low < 0.0 or high <= 0.0 or low > high:
            raise ValueError(f"Invalid mis_bounds={mis_bounds}")
        return lambda ratio: torch.where(
            (ratio >= low) & (ratio <= high), ratio, torch.zeros_like(ratio)
        )
    raise ValueError(f"Unsupported is_mode '{is_mode}', expected 'none', 'tis', or 'mis'")


class ScoreCenteringLoss(PolicyLoss):
    """Score-centered REINFORCE policy gradient loss (arXiv:2609.20807).

    Supports both:
    - Truncated top-K tail approximation (support_complete == 0): models the sampler tail
      outside head H as rho * p, producing the exact gradient of full-vocab centering under q_hat.
    - Complete support mode (support_complete == 1, e.g. K == V): exact centering over the
      full support with renormalized trainer log-probabilities.

    All importance weights and centering coefficients are strictly detached; gradients flow
    only through trainer log-probabilities. Scalar loss is normalized by T_active.
    """

    def __init__(
        self,
        is_mode: str | None = None,
        tis_clip: float | None = None,
        mis_bounds: tuple[float, float] = (0.5, 5.0),
        chunk_size: int = 1024,
        eps: float = 1e-6,
    ) -> None:
        if is_mode is None:
            effective_mode = "tis" if tis_clip is not None else "none"
        else:
            effective_mode = is_mode
        effective_tis_clip = 2.0 if tis_clip is None else tis_clip
        self.is_mode = effective_mode
        self.tis_clip = tis_clip
        self.mis_bounds = mis_bounds
        self.chunk_size = chunk_size
        self.eps = eps
        self._weight_fn = build_is_weight_fn(
            is_mode=effective_mode, tis_clip=effective_tis_clip, mis_bounds=mis_bounds
        )

    def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
        for req_key in ("top_logprob_ids", "top_logprob_vals", "support_complete"):
            if req_key not in batch.active_extras:
                raise KeyError(
                    f"ScoreCenteringLoss requires '{req_key}' in batch.active_extras"
                )

        head_ids = batch.active_extras["top_logprob_ids"].long()  # [N, K]
        head_q_logp = batch.active_extras["top_logprob_vals"].float()  # [N, K]
        sup_complete = batch.active_extras["support_complete"].bool()  # [N]
        sampled_ids = batch.active_target_ids.long()  # [N]
        if batch.active_sampling_logprobs is None:
            raise ValueError("ScoreCenteringLoss requires active_sampling_logprobs")
        sampled_q_logp = batch.active_sampling_logprobs.float()  # [N]
        advantages = batch.active_advantages.detach().float()  # [N]

        # Guard invalid slot IDs (-1) before gathering; their head_q_logp is -inf so weight is 0.
        valid_head_mask = head_ids >= 0
        safe_head_ids = head_ids.clamp(min=0)

        # Fuse sampled token and K head tokens into one chunked log-softmax gather pass.
        all_ids = torch.cat([sampled_ids.unsqueeze(-1), safe_head_ids], dim=-1)
        all_train_logp = topk_log_probs_from_logits(
            logits, all_ids, chunk_size=self.chunk_size
        )
        train_sampled_logp = all_train_logp[:, 0]  # [N]
        train_head_logp = all_train_logp[:, 1:]  # [N, K]

        # 1. Truncated top-K tail approximation branch (Appendix A).
        q_h_approx = torch.where(
            valid_head_mask, head_q_logp, torch.full_like(head_q_logp, float("-inf"))
        )
        with torch.no_grad():
            p_h = torch.where(valid_head_mask, train_head_logp.exp(), torch.zeros_like(train_head_logp))
            q_h = q_h_approx.exp()
            p_mass = p_h.sum(dim=-1)
            q_mass = q_h.sum(dim=-1)
            rho = (1.0 - q_mass).clamp_min(self.eps) / (1.0 - p_mass).clamp_min(self.eps)
            alpha = rho * self._weight_fn(1.0 / rho)
            ratio_h = torch.where(
                valid_head_mask,
                (train_head_logp - q_h_approx).clamp(min=-40.0, max=40.0).exp(),
                torch.ones_like(train_head_logp),
            )
            head_w = self._weight_fn(ratio_h)
            residual_approx = torch.where(
                valid_head_mask,
                q_h * head_w - alpha.unsqueeze(-1) * p_h,
                torch.zeros_like(p_h),
            )
        correction_approx = (residual_approx * train_head_logp).sum(dim=-1)

        # 2. Complete-support branch (exact full-vocab when K == V or verified full support).
        k_width = head_q_logp.shape[-1]
        safe_q_sup = torch.where(
            sup_complete.unsqueeze(-1),
            q_h_approx,
            torch.full_like(q_h_approx, -math.log(max(k_width, 1))),
        )
        in_sup = safe_q_sup.isfinite()
        sup_train_masked = train_head_logp.masked_fill(~in_sup, float("-inf"))
        log_sup_mass = sup_train_masked.logsumexp(dim=-1)
        p_sup_logp = (sup_train_masked - log_sup_mass.unsqueeze(-1)).masked_fill(~in_sup, 0.0)
        with torch.no_grad():
            q_sup = safe_q_sup.masked_fill(~in_sup, float("-inf")).exp()
            ratio_sup = torch.where(
                in_sup,
                (p_sup_logp - safe_q_sup).clamp(min=-40.0, max=40.0).exp(),
                torch.ones_like(q_sup),
            )
            weighted_sup = q_sup * self._weight_fn(ratio_sup)
            residual_sup = (
                weighted_sup
                - weighted_sup.sum(dim=-1, keepdim=True) * p_sup_logp.exp() * in_sup
            )
        correction_exact = (residual_sup * p_sup_logp).sum(dim=-1)

        correction = torch.where(sup_complete, correction_exact, correction_approx)
        log_norm_shift = torch.where(
            sup_complete, log_sup_mass, torch.zeros_like(log_sup_mass)
        )
        eff_sampled_logp = train_sampled_logp - log_norm_shift

        with torch.no_grad():
            sampled_ratio = (eff_sampled_logp - sampled_q_logp).clamp(
                min=-40.0, max=40.0
            ).exp()
            sampled_w = self._weight_fn(sampled_ratio)

        per_token_loss = -advantages * (sampled_w * eff_sampled_logp - correction)
        t_active = max(int(per_token_loss.numel()), 1)
        loss = per_token_loss.sum() / float(t_active)

        with torch.no_grad():
            eff_train_mass = torch.where(sup_complete, log_sup_mass.exp(), p_mass)
            metrics = {
                "sc_correction_mean": float(correction.mean().item()),
                "sc_sampler_head_mass": float(q_mass.mean().item()),
                "sc_train_head_mass": float(eff_train_mass.mean().item()),
                "sc_support_aligned_frac": float(sup_complete.float().mean().item()),
            }
        return LossOutput(loss=loss, metrics=metrics)


def build_score_centering_grpo(
    top_k_logprobs: int = 128,
    is_mode: str | None = None,
    tis_clip: float | None = None,
    mis_bounds: tuple[float, float] = (0.5, 5.0),
    normalize_std: bool = False,
    chunk_size: int = 1024,
) -> AlgorithmPlugin:
    """Construct a Score-Centering + GRPO AlgorithmPlugin with configurable top-K width."""
    return AlgorithmPlugin(
        name="score_centering_grpo",
        data_requirements=DataRequirements(
            requires_online_rollout=True,
            require_sampling_logprobs=True,
            require_model_logprobs=False,
            return_top_logprobs=top_k_logprobs,
            required_rollout_extras=("top_logprob_ids", "top_logprob_vals", "support_complete"),
            required_train_extras=("top_logprob_ids", "top_logprob_vals", "support_complete"),
            require_unfiltered_sampling=True,
        ),
        advantage_estimator=GRPOAdvantage(normalize_std=normalize_std),
        policy_loss=ScoreCenteringLoss(
            is_mode=is_mode,
            tis_clip=tis_clip,
            mis_bounds=mis_bounds,
            chunk_size=chunk_size,
        ),
    )


ALGO_REGISTRY.register("score_centering_grpo", build_score_centering_grpo())
