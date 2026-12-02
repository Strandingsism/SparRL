"""Generic rollout runtime: multi-turn RolloutWorker and ProblemWorker (model/algo/env agnostic)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
import time
from typing import Any
import uuid

import numpy as np

from sparrl.core.client import RolloutClient
from sparrl.core.store import RolloutStore
from sparrl.core.types import (
    GroupResult,
    ProblemSpec,
    RolloutRecord,
    merge_branch_segment,
)
from sparrl.plugins.base import AlgorithmPlugin, EnvPlugin, RequestHook
from sparrl.protocol.tito import (
    BranchOutput,
    FinishReason,
    GenerateReq,
    SamplingParams,
    TokenVersionSpan,
)

DecodeFn = Callable[[list[int]], str]
EncodeFn = Callable[[str], list[int]]


@dataclass(frozen=True)
class RolloutConfig:
    """Generic sampling, multi-turn, preemption, and group-admission settings."""

    group_size: int = 4
    min_valid_group_size: int = 2
    max_new_tokens: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_token_ids: tuple[int, ...] = ()
    seeds: tuple[int, ...] | None = None
    deterministic: bool = True
    drop_zero_variance_groups: bool = False
    max_turns: int = 1
    max_total_tokens: int = 4096
    max_staleness: int | None = None
    resume_preempted: bool = False
    max_preempt_retries: int = 16
    max_concurrent_tools: int = 4
    tool_timeout_sec: float = 15.0

    def validate(self) -> None:
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")
        if self.min_valid_group_size < 1 or self.min_valid_group_size > self.group_size:
            raise ValueError(
                f"min_valid_group_size ({self.min_valid_group_size}) must be in "
                f"[1, group_size={self.group_size}]"
            )
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        if self.max_total_tokens < 2:
            raise ValueError(f"max_total_tokens must be >= 2, got {self.max_total_tokens}")
        if self.max_preempt_retries < 0:
            raise ValueError(
                f"max_preempt_retries must be >= 0, got {self.max_preempt_retries}"
            )
        if self.max_concurrent_tools < 1:
            raise ValueError(
                f"max_concurrent_tools must be >= 1, got {self.max_concurrent_tools}"
            )
        if self.tool_timeout_sec <= 0.0:
            raise ValueError(
                f"tool_timeout_sec must be > 0.0, got {self.tool_timeout_sec}"
            )
        if self.max_staleness is not None and self.max_staleness < 0:
            raise ValueError(
                f"max_staleness must be >= 0 or None, got {self.max_staleness}"
            )


class RolloutWorker:
    """Executes single- or multi-turn TITO rollouts with unified preemption resume."""

    def __init__(
        self,
        client: RolloutClient,
        algorithm: AlgorithmPlugin,
        decode_fn: DecodeFn,
        encode_fn: EncodeFn | None = None,
        request_hook: RequestHook | None = None,
        current_version_fn: Callable[[], int] | None = None,
    ) -> None:
        self.client = client
        self.algorithm = algorithm
        self.decode_fn = decode_fn
        self.encode_fn = encode_fn
        self.request_hook = request_hook
        self.current_version_fn = current_version_fn
        self._tool_sem: asyncio.Semaphore | None = None
        self._tool_sem_limit: int | None = None
        self._tool_sem_loop: asyncio.AbstractEventLoop | None = None

    def _get_tool_semaphore(self, limit: int) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if (
            self._tool_sem is None
            or self._tool_sem_loop is not loop
            or self._tool_sem_limit != limit
        ):
            self._tool_sem = asyncio.Semaphore(limit)
            self._tool_sem_loop = loop
            self._tool_sem_limit = limit
        return self._tool_sem

    def build_generate_req(
        self,
        problem: ProblemSpec,
        group_id: str,
        rollout_ids: list[str],
        cfg: RolloutConfig,
        rollout_start_ts: float,
        *,
        token_ids: list[int] | None = None,
        max_new_tokens: int | None = None,
        parent_rollout_id: str | None = None,
        branch_seed: int | None = None,
        turn_idx: int = 0,
        preempt_retry: int = 0,
    ) -> GenerateReq:
        reqs = self.algorithm.data_requirements
        if reqs.require_unfiltered_sampling and (cfg.top_p < 1.0 or cfg.top_k != -1):
            raise ValueError(
                f"Algorithm '{self.algorithm.name}' requires unfiltered sampling "
                f"(top_p=1.0, top_k=-1), got top_p={cfg.top_p}, top_k={cfg.top_k}"
            )

        effective_tokens = list(
            problem.prompt_token_ids if token_ids is None else token_ids
        )
        remaining_total = cfg.max_total_tokens - len(effective_tokens)
        base_budget = cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        clamped_budget = min(base_budget, remaining_total)
        if clamped_budget <= 0:
            raise ValueError(
                f"No remaining token budget for problem '{problem.problem_id}': "
                f"len(token_ids)={len(effective_tokens)}, max_total_tokens={cfg.max_total_tokens}, "
                f"requested_max_new={base_budget}"
            )

        overrides: dict[str, Any] = {}
        if self.request_hook is not None:
            overrides = dict(
                self.request_hook(
                    problem,
                    {
                        "group_id": group_id,
                        "rollout_ids": list(rollout_ids),
                        "parent_rollout_id": parent_rollout_id,
                        "rollout_start_ts": rollout_start_ts,
                        "turn_idx": turn_idx,
                        "preempt_retry": preempt_retry,
                    },
                )
            )

        seeds_override = overrides.pop("seeds", None)
        if seeds_override is not None:
            seeds_list: list[int] | None = list(seeds_override)
        elif len(rollout_ids) == 1:
            if branch_seed is not None:
                seeds_list = [branch_seed + turn_idx * 1009 + preempt_retry * 37]
            elif cfg.seeds is not None and len(cfg.seeds) == 1:
                seeds_list = [cfg.seeds[0] + turn_idx * 1009 + preempt_retry * 37]
            else:
                seeds_list = None
        else:
            seeds_list = list(cfg.seeds) if cfg.seeds is not None else None

        if preempt_retry > 0:
            # Turn budget is established on the turn's first request; continuations only
            # spend the remaining balance and must not be inflated by RequestHook.
            overrides.pop("max_new_tokens", None)
            final_new = clamped_budget
        else:
            requested_new = int(overrides.pop("max_new_tokens", clamped_budget))
            final_new = min(requested_new, remaining_total)
        if final_new <= 0:
            raise ValueError(
                f"Effective max_new_tokens must be >= 1 after max_total_tokens clamp, got {final_new}"
            )

        sp = SamplingParams(
            max_new_tokens=final_new,
            temperature=float(overrides.pop("temperature", cfg.temperature)),
            top_p=float(overrides.pop("top_p", cfg.top_p)),
            top_k=int(overrides.pop("top_k", cfg.top_k)),
            stop_token_ids=list(overrides.pop("stop_token_ids", cfg.stop_token_ids)),
            seeds=seeds_list,
            return_top_logprobs=max(
                int(overrides.pop("return_top_logprobs", 0)),
                reqs.return_top_logprobs,
            ),
        )
        sp.validate(num_branches=len(rollout_ids))

        return GenerateReq(
            req_id=f"req-{group_id}-{uuid.uuid4().hex[:8]}",
            rollout_ids=rollout_ids,
            token_ids=effective_tokens,
            n=len(rollout_ids),
            parent_rollout_id=parent_rollout_id,
            group_id=group_id,
            rollout_start_ts=rollout_start_ts,
            sampling_params=sp,
            loop_budget=overrides.pop("loop_budget", None),
            return_routing_trace=bool(overrides.pop("return_routing_trace", False)),
            return_model_logprobs=bool(
                overrides.pop("return_model_logprobs", reqs.require_model_logprobs)
            ),
            deterministic=bool(overrides.pop("deterministic", cfg.deterministic)),
        )

    def _validate_rollout_extras_alignment(
        self,
        extras_chunks: dict[str, list[np.ndarray]],
        expected_active_tokens: int,
    ) -> None:
        req_extras = self.algorithm.data_requirements.required_rollout_extras
        if not req_extras or expected_active_tokens == 0:
            return
        missing: list[str] = []
        for k in req_extras:
            chunks = extras_chunks.get(k)
            total_rows = sum(int(c.shape[0]) for c in chunks) if chunks else 0
            if total_rows != expected_active_tokens:
                missing.append(k)
        if missing:
            raise RuntimeError(
                f"Algorithm '{self.algorithm.name}' requires rollout extras {missing} "
                f"for all {expected_active_tokens} generated tokens, "
                f"got keys {sorted(extras_chunks)}"
            )

    async def _advance_branch(
        self,
        initial_branch: BranchOutput,
        branch_idx: int,
        initial_turn_budget: int,
        problem: ProblemSpec,
        env_plugin: EnvPlugin,
        cfg: RolloutConfig,
        group_id: str,
        start_ts: float,
        tool_sem: asyncio.Semaphore,
        ver_fn: Callable[[], int] | None,
    ) -> tuple[RolloutRecord | None, int]:
        token_ids = list(problem.prompt_token_ids)
        loss_mask = [0] * len(token_ids)
        slps: list[float] = []
        versions: list[TokenVersionSpan] = []
        extras_chunks: dict[str, list[np.ndarray]] = {}
        turn_boundaries: list[int] = []

        turn_idx = 0
        turn_budget = initial_turn_budget
        turn_generated = 0
        turn_gen_tokens: list[int] = []
        last_non_empty_turn_tokens: list[int] = []
        total_active_tokens = 0
        preempt_retries = 0
        preempted_resumes = 0

        env_state: Any = None
        env_initialized = False
        min_ver: int | None = None
        max_ver: int | None = None
        current_branch = initial_branch
        final_finish_reason = str(initial_branch.finish_reason)
        root_rollout_id = initial_branch.rollout_id
        branch_seed = (
            cfg.seeds[branch_idx]
            if cfg.seeds is not None and branch_idx < len(cfg.seeds)
            else None
        )

        try:
            while True:
                reason = current_branch.finish_reason
                if reason in (FinishReason.ERROR, FinishReason.ABORTED):
                    return None, preempted_resumes

                if reason == FinishReason.PREEMPTED:
                    if not cfg.resume_preempted:
                        return None, preempted_resumes

                    r = len(current_branch.output_token_ids)
                    min_ver, max_ver = merge_branch_segment(
                        token_ids=token_ids,
                        loss_mask=loss_mask,
                        sampling_logprobs=slps,
                        token_versions=versions,
                        extras=extras_chunks,
                        branch=current_branch,
                    )
                    if r > 0:
                        total_active_tokens += r
                        self._validate_rollout_extras_alignment(
                            extras_chunks, total_active_tokens
                        )
                        turn_generated += r
                        turn_gen_tokens.extend(current_branch.output_token_ids)

                    # Unified staleness gate: checks accumulated trajectory history even on empty PREEMPTED.
                    if cfg.max_staleness is not None and min_ver is not None:
                        assert ver_fn is not None
                        if ver_fn() - min_ver > cfg.max_staleness:
                            return None, preempted_resumes

                    remaining_turn = turn_budget - turn_generated
                    remaining_total = cfg.max_total_tokens - len(token_ids)
                    next_budget = min(remaining_turn, remaining_total)

                    if next_budget > 0:
                        if preempt_retries >= cfg.max_preempt_retries:
                            return None, preempted_resumes
                        preempt_retries += 1
                        preempted_resumes += 1
                        cont_req = self.build_generate_req(
                            problem=problem,
                            group_id=group_id,
                            rollout_ids=[f"{root_rollout_id}-t{turn_idx}-r{preempt_retries}"],
                            cfg=cfg,
                            rollout_start_ts=start_ts,
                            token_ids=token_ids,
                            max_new_tokens=next_budget,
                            parent_rollout_id=root_rollout_id,
                            branch_seed=branch_seed,
                            turn_idx=turn_idx,
                            preempt_retry=preempt_retries,
                        )
                        cont_resp = await self.client.generate(cont_req)
                        if not cont_resp.branches:
                            return None, preempted_resumes
                        current_branch = cont_resp.branches[0]
                        continue

                    final_finish_reason = str(FinishReason.LENGTH)

                elif reason in (FinishReason.STOP, FinishReason.LENGTH):
                    r = len(current_branch.output_token_ids)
                    min_ver, max_ver = merge_branch_segment(
                        token_ids=token_ids,
                        loss_mask=loss_mask,
                        sampling_logprobs=slps,
                        token_versions=versions,
                        extras=extras_chunks,
                        branch=current_branch,
                    )
                    if r > 0:
                        total_active_tokens += r
                        self._validate_rollout_extras_alignment(
                            extras_chunks, total_active_tokens
                        )
                        turn_generated += r
                        turn_gen_tokens.extend(current_branch.output_token_ids)
                    final_finish_reason = str(reason)
                else:
                    return None, preempted_resumes

                # End-of-turn checks after STOP / LENGTH (or budget exhaustion on PREEMPTED).
                if turn_gen_tokens:
                    last_non_empty_turn_tokens = list(turn_gen_tokens)
                if total_active_tokens == 0:
                    return None, preempted_resumes

                if (
                    env_plugin.env_adapter is None
                    or turn_idx + 1 >= cfg.max_turns
                    or len(token_ids) >= cfg.max_total_tokens
                ):
                    turn_boundaries.append(len(token_ids))
                    break

                if self.encode_fn is None:
                    raise ValueError(
                        "Multi-turn rollouts with env_adapter require RolloutWorker.encode_fn"
                    )

                turn_text = self.decode_fn(turn_gen_tokens)
                async with tool_sem:
                    try:
                        if not env_initialized:
                            env_state = await asyncio.wait_for(
                                env_plugin.env_adapter.reset(problem),
                                timeout=cfg.tool_timeout_sec,
                            )
                            env_initialized = True
                        step_res = await asyncio.wait_for(
                            env_plugin.env_adapter.step(env_state, turn_text),
                            timeout=cfg.tool_timeout_sec,
                        )
                    except Exception:
                        return None, preempted_resumes

                if step_res.done:
                    turn_boundaries.append(len(token_ids))
                    break

                obs_token_ids = list(self.encode_fn(step_res.observation))
                remaining_total = cfg.max_total_tokens - len(token_ids)
                clipped_obs = obs_token_ids[: max(remaining_total, 0)]
                if clipped_obs:
                    token_ids.extend(clipped_obs)
                    loss_mask.extend([0] * len(clipped_obs))
                turn_boundaries.append(len(token_ids))

                # Hard total budget boundary (>= handles both truncated and exact-fill observations).
                if len(token_ids) >= cfg.max_total_tokens:
                    break

                # Avoid spending a new generation turn on a trajectory that already exceeded max_staleness.
                if (
                    cfg.max_staleness is not None
                    and min_ver is not None
                    and ver_fn is not None
                    and ver_fn() - min_ver > cfg.max_staleness
                ):
                    return None, preempted_resumes

                turn_idx += 1
                turn_generated = 0
                turn_gen_tokens = []
                next_budget = min(cfg.max_new_tokens, cfg.max_total_tokens - len(token_ids))
                next_req = self.build_generate_req(
                    problem=problem,
                    group_id=group_id,
                    rollout_ids=[f"{root_rollout_id}-t{turn_idx}"],
                    cfg=cfg,
                    rollout_start_ts=start_ts,
                    token_ids=token_ids,
                    max_new_tokens=next_budget,
                    parent_rollout_id=root_rollout_id,
                    branch_seed=branch_seed,
                    turn_idx=turn_idx,
                    preempt_retry=0,
                )
                turn_budget = next_req.sampling_params.max_new_tokens
                next_resp = await self.client.generate(next_req)
                if not next_resp.branches:
                    return None, preempted_resumes
                current_branch = next_resp.branches[0]

        finally:
            if env_initialized and env_plugin.env_adapter is not None:
                try:
                    await asyncio.wait_for(
                        env_plugin.env_adapter.close(env_state),
                        timeout=cfg.tool_timeout_sec,
                    )
                except Exception:
                    pass

        merged_extras = {
            k: np.concatenate(chunks, axis=0) for k, chunks in extras_chunks.items()
        }
        self._validate_rollout_extras_alignment(extras_chunks, total_active_tokens)

        slp_arr: np.ndarray | None = np.asarray(slps, dtype=np.float32)
        if self.algorithm.data_requirements.require_sampling_logprobs and (
            slp_arr is None or len(slp_arr) != total_active_tokens
        ):
            raise RuntimeError(
                f"Algorithm '{self.algorithm.name}' requires sampling_logprobs "
                f"of length {total_active_tokens}"
            )

        grade_tokens = last_non_empty_turn_tokens
        response_text = self.decode_fn(grade_tokens)
        async with tool_sem:
            reward = float(
                await env_plugin.per_rollout_grader.agrade(
                    problem=problem,
                    response_text=response_text,
                    response_token_ids=list(grade_tokens),
                )
            )
        return (
            RolloutRecord(
                rollout_id=root_rollout_id,
                group_id=group_id,
                problem_id=problem.problem_id,
                parent_rollout_id=None,
                token_ids=token_ids,
                loss_mask=loss_mask,
                sampling_logprobs=slp_arr,
                token_versions=versions,
                finish_reason=final_finish_reason,
                reward=reward,
                rollout_start_ts=start_ts,
                advantage=None,
                extras=merged_extras,
                min_policy_version=min_ver,
                max_policy_version=max_ver,
                turn_boundaries=turn_boundaries,
            ),
            preempted_resumes,
        )

    async def _run_group_with_stats(
        self,
        problem: ProblemSpec,
        env_plugin: EnvPlugin,
        cfg: RolloutConfig,
        group_id: str | None = None,
        current_version_fn: Callable[[], int] | None = None,
    ) -> tuple[list[RolloutRecord], int]:
        cfg.validate()
        ver_fn = current_version_fn or self.current_version_fn
        if cfg.resume_preempted and cfg.max_staleness is not None and ver_fn is None:
            raise ValueError(
                "RolloutConfig.max_staleness with resume_preempted=True requires current_version_fn"
            )

        gid = group_id or f"grp-{problem.problem_id}-{uuid.uuid4().hex[:8]}"
        start_ts = time.time()
        rollout_ids = [f"{gid}-b{i}" for i in range(cfg.group_size)]
        req = self.build_generate_req(problem, gid, rollout_ids, cfg, start_ts)
        resp = await self.client.generate(req)

        tool_sem = self._get_tool_semaphore(cfg.max_concurrent_tools)
        initial_turn_budget = req.sampling_params.max_new_tokens
        branch_results = await asyncio.gather(
            *(
                self._advance_branch(
                    initial_branch=br,
                    branch_idx=idx,
                    initial_turn_budget=initial_turn_budget,
                    problem=problem,
                    env_plugin=env_plugin,
                    cfg=cfg,
                    group_id=gid,
                    start_ts=start_ts,
                    tool_sem=tool_sem,
                    ver_fn=ver_fn,
                )
                for idx, br in enumerate(resp.branches)
            )
        )

        records: list[RolloutRecord] = []
        total_resumes = 0
        for rec, resumes in branch_results:
            total_resumes += resumes
            if rec is not None:
                records.append(rec)
        return records, total_resumes

    async def run_group(
        self,
        problem: ProblemSpec,
        env_plugin: EnvPlugin,
        cfg: RolloutConfig,
        group_id: str | None = None,
        current_version_fn: Callable[[], int] | None = None,
    ) -> list[RolloutRecord]:
        """Run single- or multi-turn TITO rollout group with optional preemption resume."""
        records, _ = await self._run_group_with_stats(
            problem=problem,
            env_plugin=env_plugin,
            cfg=cfg,
            group_id=group_id,
            current_version_fn=current_version_fn,
        )
        return records

    async def run_group_single_turn(
        self,
        problem: ProblemSpec,
        env_plugin: EnvPlugin,
        cfg: RolloutConfig,
        group_id: str | None = None,
    ) -> list[RolloutRecord]:
        """M2-1 synchronous single-turn path (never resumes PREEMPTED branches)."""
        single_cfg = replace(cfg, max_turns=1, resume_preempted=False)
        records, _ = await self._run_group_with_stats(
            problem=problem,
            env_plugin=env_plugin,
            cfg=single_cfg,
            group_id=group_id,
        )
        return records


class ProblemWorker:
    """Manages group rollout collection, grading, enrichment, advantages, and store writes."""

    def __init__(
        self,
        rollout_worker: RolloutWorker,
        store: RolloutStore,
        env_plugin: EnvPlugin,
        algorithm: AlgorithmPlugin,
        config: RolloutConfig,
    ) -> None:
        self.rollout_worker = rollout_worker
        self.store = store
        self.env_plugin = env_plugin
        self.algorithm = algorithm
        self.config = config

    async def execute_problem(
        self,
        problem: ProblemSpec,
        group_id: str | None = None,
        *,
        config_override: RolloutConfig | None = None,
        current_version_fn: Callable[[], int] | None = None,
    ) -> GroupResult | None:
        cfg = config_override or self.config
        records, preempted_resumes = await self.rollout_worker._run_group_with_stats(
            problem=problem,
            env_plugin=self.env_plugin,
            cfg=cfg,
            group_id=group_id,
            current_version_fn=current_version_fn,
        )
        if len(records) < cfg.min_valid_group_size:
            return None

        if self.env_plugin.group_grader is not None:
            adjusted = self.env_plugin.group_grader.grade_group(problem, records)
            for rec, r_val in zip(records, adjusted, strict=True):
                rec.reward = float(r_val)

        if self.algorithm.record_enricher is not None:
            await self.algorithm.record_enricher.enrich(records)

        # Stage-2 validation: verify train-time extras and required logprobs after enrichment.
        reqs = self.algorithm.data_requirements
        for rec in records:
            if reqs.require_sampling_logprobs and rec.sampling_logprobs is None:
                raise RuntimeError(
                    f"Algorithm '{self.algorithm.name}' requires sampling_logprobs, "
                    f"but rollout '{rec.rollout_id}' has sampling_logprobs=None"
                )
            missing_train = [k for k in reqs.required_train_extras if k not in rec.extras]
            if missing_train:
                raise RuntimeError(
                    f"Algorithm '{self.algorithm.name}' requires train extras {missing_train} "
                    f"after enrichment, but rollout '{rec.rollout_id}' only has {sorted(rec.extras)}"
                )

        advantages = self.algorithm.advantage_estimator.compute(records)
        scalar_advs: list[float] = []
        for rec, adv in zip(records, advantages, strict=True):
            rec.advantage = adv
            if isinstance(adv, np.ndarray):
                scalar_advs.append(float(adv.mean()) if adv.size else 0.0)
            else:
                scalar_advs.append(float(adv))

        mean_turns = sum(max(len(r.turn_boundaries), 1) for r in records) / len(records)
        is_zero_var = all(abs(a) < 1e-12 for a in scalar_advs)
        if is_zero_var and cfg.drop_zero_variance_groups:
            return GroupResult(
                group_id=records[0].group_id,
                problem_id=problem.problem_id,
                rollout_refs=[],
                rewards=[r.reward for r in records],
                advantages=scalar_advs,
                min_policy_version=None,
                max_policy_version=None,
                skipped_zero_variance=True,
                mean_turns=mean_turns,
                preempted_resumes=preempted_resumes,
            )

        refs = [self.store.put(rec) for rec in records]
        vers_min = [r.min_policy_version for r in records if r.min_policy_version is not None]
        vers_max = [r.max_policy_version for r in records if r.max_policy_version is not None]
        return GroupResult(
            group_id=records[0].group_id,
            problem_id=problem.problem_id,
            rollout_refs=refs,
            rewards=[r.reward for r in records],
            advantages=scalar_advs,
            min_policy_version=min(vers_min) if vers_min else None,
            max_policy_version=max(vers_max) if vers_max else None,
            skipped_zero_variance=is_zero_var,
            mean_turns=mean_turns,
            preempted_resumes=preempted_resumes,
        )
