"""Generic core data structures, version-offset conversion, and Next-Token Shift packing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from sparrl.protocol.tito import BranchOutput, TokenVersionSpan


@dataclass(frozen=True)
class ProblemSpec:
    """Generic task specification passed from CurriculumSampler to ProblemWorker."""

    problem_id: str
    prompt_token_ids: list[int]
    prompt_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutRecord:
    """Immutable-schema trajectory record stored in RolloutStore.

    Indexing contract:
    - token_ids and loss_mask both have full sequence length L = P + R (loss_mask[0] == 0).
    - sampling_logprobs has shape [R] aligned to loss_mask == 1 positions, or None for offline data.
    - token_versions stores global offsets into token_ids (not segment-local offsets).
    - extras holds optional per-generated-token arrays whose axis-0 length equals R.
    - turn_boundaries stores cumulative global end indices in token_ids after each completed turn.
    """

    rollout_id: str
    group_id: str
    problem_id: str
    parent_rollout_id: str | None
    token_ids: list[int]
    loss_mask: list[int]
    sampling_logprobs: np.ndarray | None
    token_versions: list[TokenVersionSpan]
    finish_reason: str
    reward: float
    rollout_start_ts: float
    advantage: float | np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    min_policy_version: int | None = None
    max_policy_version: int | None = None
    turn_boundaries: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class GroupResult:
    """Lightweight control-plane summary returned from ProblemWorker to Controller."""

    group_id: str
    problem_id: str
    rollout_refs: list[str]
    rewards: list[float]
    advantages: list[float]
    min_policy_version: int | None
    max_policy_version: int | None
    skipped_zero_variance: bool = False
    mean_turns: float = 1.0
    preempted_resumes: int = 0


@dataclass
class SequenceBatch:
    """Packed unpadded training batch using strict Next-Token Shift alignment."""

    rollout_ids: tuple[str, ...]
    input_ids: torch.Tensor  # [T_total] int64
    position_ids: torch.Tensor  # [T_total] int64
    cu_seqlens: torch.Tensor  # [B + 1] int32
    active_indices: torch.Tensor  # [T_active] int64 (indices in [0, T_total))
    active_target_ids: torch.Tensor  # [T_active] int64
    active_sampling_logprobs: torch.Tensor | None  # [T_active] float32 or None for offline data
    active_advantages: torch.Tensor  # [T_active] float32
    active_extras: dict[str, torch.Tensor]
    min_policy_version: int | None
    max_policy_version: int | None

    def to(self, device: torch.device | str) -> SequenceBatch:
        return SequenceBatch(
            rollout_ids=self.rollout_ids,
            input_ids=self.input_ids.to(device=device),
            position_ids=self.position_ids.to(device=device),
            cu_seqlens=self.cu_seqlens.to(device=device),
            active_indices=self.active_indices.to(device=device),
            active_target_ids=self.active_target_ids.to(device=device),
            active_sampling_logprobs=(
                self.active_sampling_logprobs.to(device=device)
                if self.active_sampling_logprobs is not None
                else None
            ),
            active_advantages=self.active_advantages.to(device=device),
            active_extras={k: v.to(device=device) for k, v in self.active_extras.items()},
            min_policy_version=self.min_policy_version,
            max_policy_version=self.max_policy_version,
        )


@dataclass
class LossOutput:
    """Scalar differentiable objective plus detached diagnostic metrics."""

    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)


def decode_branch_extras(branch: BranchOutput) -> dict[str, np.ndarray]:
    """Decode optional wire-level per-generated-token arrays from a BranchOutput."""
    r = len(branch.output_token_ids)
    extras: dict[str, np.ndarray] = {}
    if branch.model_logprobs is not None:
        if len(branch.model_logprobs) != r:
            raise ValueError(
                f"model_logprobs len {len(branch.model_logprobs)} != output_token_ids len {r}"
            )
        extras["model_logprobs"] = np.asarray(branch.model_logprobs, dtype=np.float32)

    if branch.top_logprob_k > 0 and r > 0:
        if (
            branch.top_logprob_ids is None
            or branch.top_logprob_vals is None
            or branch.support_complete is None
        ):
            raise ValueError(
                "BranchOutput with top_logprob_k > 0 is missing candidate payload buffers"
            )
        k = branch.top_logprob_k
        ids = np.frombuffer(branch.top_logprob_ids, dtype="<i4").copy().reshape(r, k)
        vals = np.frombuffer(branch.top_logprob_vals, dtype="<f4").copy().reshape(r, k)
        sup = np.frombuffer(branch.support_complete, dtype=np.uint8).copy().reshape(r)
        extras["top_logprob_ids"] = ids
        extras["top_logprob_vals"] = vals
        extras["support_complete"] = sup
    return extras


def merge_branch_segment(
    token_ids: list[int],
    loss_mask: list[int],
    sampling_logprobs: list[float],
    token_versions: list[TokenVersionSpan],
    extras: dict[str, list[np.ndarray]],
    branch: BranchOutput,
) -> tuple[int | None, int | None]:
    """Append one BranchOutput segment in-place, converting local version offsets to global.

    Safely handles empty PREEMPTED outputs (output_token_ids == [] and token_versions == [])
    without failing or inventing synthetic staleness versions.
    Returns (min_policy_version, max_policy_version) across all accumulated generated spans.
    """
    r = len(branch.output_token_ids)
    if len(branch.sampling_logprobs) != r:
        raise ValueError(
            f"sampling_logprobs len {len(branch.sampling_logprobs)} != output_token_ids len {r}"
        )

    if r > 0:
        seg_global_start = len(token_ids)
        token_ids.extend(branch.output_token_ids)
        loss_mask.extend([1] * r)
        sampling_logprobs.extend(branch.sampling_logprobs)

        covered = 0
        for span in branch.token_versions:
            if span.start_offset < 0 or span.length <= 0:
                raise ValueError(f"Invalid TokenVersionSpan: {span}")
            global_start = seg_global_start + span.start_offset
            if (
                token_versions
                and token_versions[-1].policy_version == span.policy_version
                and token_versions[-1].start_offset + token_versions[-1].length
                == global_start
            ):
                token_versions[-1].length += span.length
            else:
                token_versions.append(
                    TokenVersionSpan(
                        start_offset=global_start,
                        length=span.length,
                        policy_version=span.policy_version,
                    )
                )
            covered += span.length
        if covered != r:
            raise ValueError(
                f"TokenVersionSpan lengths ({covered}) do not match output_token_ids len ({r})"
            )

        seg_extras = decode_branch_extras(branch)
        for key, arr in seg_extras.items():
            extras.setdefault(key, []).append(arr)

    if not token_versions:
        return None, None
    versions = [s.policy_version for s in token_versions]
    return min(versions), max(versions)


class SequencePacker:
    """Packs variable-length RolloutRecords into a contiguous Next-Token Shift SequenceBatch."""

    @staticmethod
    def pack(
        records: Sequence[RolloutRecord],
        device: torch.device | str = "cpu",
    ) -> SequenceBatch:
        if not records:
            raise ValueError("Cannot pack an empty sequence of RolloutRecords")

        all_input_ids: list[int] = []
        all_pos_ids: list[int] = []
        cu_seqlens: list[int] = [0]
        active_indices: list[int] = []
        active_targets: list[int] = []
        active_slps: list[np.ndarray] = []
        active_advs: list[np.ndarray] = []
        has_sampling_logprobs = records[0].sampling_logprobs is not None
        extra_keys = set(records[0].extras.keys())
        extras_lists: dict[str, list[np.ndarray]] = {k: [] for k in extra_keys}

        min_ver: int | None = None
        max_ver: int | None = None
        cursor = 0

        for rec in records:
            seq_len = len(rec.token_ids)
            if seq_len < 2:
                raise ValueError(
                    f"Rollout '{rec.rollout_id}' has length {seq_len} < 2"
                )
            if len(rec.loss_mask) != seq_len:
                raise ValueError(
                    f"Rollout '{rec.rollout_id}' loss_mask len {len(rec.loss_mask)} != {seq_len}"
                )
            if rec.loss_mask[0] != 0:
                raise ValueError(
                    f"Rollout '{rec.rollout_id}' must have loss_mask[0] == 0 (prompt boundary)"
                )
            if (rec.sampling_logprobs is not None) != has_sampling_logprobs:
                raise ValueError(
                    f"Inconsistent sampling_logprobs presence across batch at rollout '{rec.rollout_id}'"
                )
            if set(rec.extras.keys()) != extra_keys:
                raise ValueError(
                    f"Inconsistent extras keys across batch: expected {sorted(extra_keys)}, "
                    f"got {sorted(rec.extras.keys())} in '{rec.rollout_id}'"
                )

            inp = rec.token_ids[:-1]
            tgt = rec.token_ids[1:]
            smask = rec.loss_mask[1:]
            n_inp = len(inp)
            local_active = [i for i, m in enumerate(smask) if m == 1]
            r = len(local_active)
            if has_sampling_logprobs:
                assert rec.sampling_logprobs is not None
                if len(rec.sampling_logprobs) != r:
                    raise ValueError(
                        f"Rollout '{rec.rollout_id}' sampling_logprobs len "
                        f"{len(rec.sampling_logprobs)} != active count {r}"
                    )
                active_slps.append(np.asarray(rec.sampling_logprobs, dtype=np.float32))

            all_input_ids.extend(inp)
            all_pos_ids.extend(range(n_inp))
            active_indices.extend(cursor + i for i in local_active)
            active_targets.extend(tgt[i] for i in local_active)

            if rec.advantage is None:
                adv_arr = np.zeros((r,), dtype=np.float32)
            elif isinstance(rec.advantage, np.ndarray):
                if rec.advantage.shape != (r,):
                    raise ValueError(
                        f"Rollout '{rec.rollout_id}' advantage shape {rec.advantage.shape} != ({r},)"
                    )
                adv_arr = rec.advantage.astype(np.float32, copy=False)
            else:
                adv_arr = np.full((r,), float(rec.advantage), dtype=np.float32)
            active_advs.append(adv_arr)

            for k in extra_keys:
                arr = rec.extras[k]
                if arr.shape[0] != r:
                    raise ValueError(
                        f"Rollout '{rec.rollout_id}' extra '{k}' axis-0 len {arr.shape[0]} != {r}"
                    )
                extras_lists[k].append(arr)

            if rec.min_policy_version is not None:
                min_ver = (
                    rec.min_policy_version
                    if min_ver is None
                    else min(min_ver, rec.min_policy_version)
                )
            if rec.max_policy_version is not None:
                max_ver = (
                    rec.max_policy_version
                    if max_ver is None
                    else max(max_ver, rec.max_policy_version)
                )

            cursor += n_inp
            cu_seqlens.append(cursor)

        if not active_indices:
            raise ValueError("Packed batch contains zero active loss_mask tokens")

        active_extras_t: dict[str, torch.Tensor] = {}
        for k, chunks in extras_lists.items():
            merged = np.concatenate(chunks, axis=0)
            active_extras_t[k] = torch.from_numpy(np.ascontiguousarray(merged)).to(
                device=device
            )

        active_slp_tensor = (
            torch.from_numpy(
                np.ascontiguousarray(np.concatenate(active_slps, axis=0))
            ).to(device=device)
            if has_sampling_logprobs
            else None
        )

        return SequenceBatch(
            rollout_ids=tuple(r.rollout_id for r in records),
            input_ids=torch.tensor(all_input_ids, dtype=torch.int64, device=device),
            position_ids=torch.tensor(all_pos_ids, dtype=torch.int64, device=device),
            cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
            active_indices=torch.tensor(active_indices, dtype=torch.int64, device=device),
            active_target_ids=torch.tensor(active_targets, dtype=torch.int64, device=device),
            active_sampling_logprobs=active_slp_tensor,
            active_advantages=torch.from_numpy(
                np.ascontiguousarray(np.concatenate(active_advs, axis=0))
            ).to(device=device),
            active_extras=active_extras_t,
            min_policy_version=min_ver,
            max_policy_version=max_ver,
        )
