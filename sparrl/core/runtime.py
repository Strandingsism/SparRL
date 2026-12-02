"""Generic rollout runtime: RolloutWorker and ProblemWorker (model/algo/env agnostic)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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
    FinishReason,
    GenerateReq,
    SamplingParams,
    TokenVersionSpan,
)

DecodeFn = Callable[[list[int]], str]


@dataclass(frozen=True)
class RolloutConfig:
    """Generic sampling and group-admission settings for RolloutRuntime."""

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


class RolloutWorker:
    """Executes TITO generation requests and turns responses into validated RolloutRecords."""

    def __init__(
        self,
        client: RolloutClient,
        algorithm: AlgorithmPlugin,
        decode_fn: DecodeFn,
        request_hook: RequestHook | None = None,
    ) -> None:
        self.client = client
        self.algorithm = algorithm
        self.decode_fn = decode_fn
        self.request_hook = request_hook

    def build_generate_req(
        self,
        problem: ProblemSpec,
        group_id: str,
        rollout_ids: list[str],
        cfg: RolloutConfig,
        rollout_start_ts: float,
    ) -> GenerateReq:
        reqs = self.algorithm.data_requirements
        if reqs.require_unfiltered_sampling and (cfg.top_p < 1.0 or cfg.top_k != -1):
            raise ValueError(
                f"Algorithm '{self.algorithm.name}' requires unfiltered sampling "
                f"(top_p=1.0, top_k=-1), got top_p={cfg.top_p}, top_k={cfg.top_k}"
            )

        overrides: dict[str, Any] = {}
        if self.request_hook is not None:
            overrides = dict(
                self.request_hook(
                    problem,
                    {
                        "group_id": group_id,
                        "rollout_ids": list(rollout_ids),
                        "rollout_start_ts": rollout_start_ts,
                    },
                )
            )

        seeds_override = overrides.pop("seeds", None)
        seeds_list = (
            list(seeds_override)
            if seeds_override is not None
            else (list(cfg.seeds) if cfg.seeds is not None else None)
        )
        sp = SamplingParams(
            max_new_tokens=int(overrides.pop("max_new_tokens", cfg.max_new_tokens)),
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
            token_ids=list(problem.prompt_token_ids),
            n=len(rollout_ids),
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

    async def run_group_single_turn(
        self,
        problem: ProblemSpec,
        env_plugin: EnvPlugin,
        cfg: RolloutConfig,
        group_id: str | None = None,
    ) -> list[RolloutRecord]:
        gid = group_id or f"grp-{problem.problem_id}-{uuid.uuid4().hex[:8]}"
        start_ts = time.time()
        rollout_ids = [f"{gid}-b{i}" for i in range(cfg.group_size)]
        req = self.build_generate_req(problem, gid, rollout_ids, cfg, start_ts)
        resp = await self.client.generate(req)

        records: list[RolloutRecord] = []
        req_extras = self.algorithm.data_requirements.required_extras
        for br in resp.branches:
            # Single-turn synchronous path only accepts complete terminal rollouts;
            # partial PREEMPTED branches must never be graded or fed into group advantages.
            if br.finish_reason not in (FinishReason.STOP, FinishReason.LENGTH):
                continue
            token_ids = list(problem.prompt_token_ids)
            loss_mask = [0] * len(token_ids)
            slps: list[float] = []
            versions: list[TokenVersionSpan] = []
            extras_chunks: dict[str, list[np.ndarray]] = {}

            min_ver, max_ver = merge_branch_segment(
                token_ids=token_ids,
                loss_mask=loss_mask,
                sampling_logprobs=slps,
                token_versions=versions,
                extras=extras_chunks,
                branch=br,
            )
            if not br.output_token_ids:
                continue

            merged_extras = {
                k: np.concatenate(chunks, axis=0) for k, chunks in extras_chunks.items()
            }
            missing = [k for k in req_extras if k not in merged_extras]
            if missing:
                raise RuntimeError(
                    f"Algorithm '{self.algorithm.name}' requires extras {missing}, "
                    f"but inference response only provided {sorted(merged_extras)}"
                )

            response_text = self.decode_fn(br.output_token_ids)
            reward = float(
                env_plugin.per_rollout_grader.grade(
                    problem=problem,
                    response_text=response_text,
                    response_token_ids=list(br.output_token_ids),
                )
            )
            records.append(
                RolloutRecord(
                    rollout_id=br.rollout_id,
                    group_id=gid,
                    problem_id=problem.problem_id,
                    parent_rollout_id=None,
                    token_ids=token_ids,
                    loss_mask=loss_mask,
                    sampling_logprobs=np.asarray(slps, dtype=np.float32),
                    token_versions=versions,
                    finish_reason=str(br.finish_reason),
                    reward=reward,
                    rollout_start_ts=start_ts,
                    advantage=None,
                    extras=merged_extras,
                    min_policy_version=min_ver,
                    max_policy_version=max_ver,
                )
            )
        return records


class ProblemWorker:
    """Manages group-level rollout collection, grading, advantage estimation, and store writes."""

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
        self, problem: ProblemSpec, group_id: str | None = None
    ) -> GroupResult | None:
        records = await self.rollout_worker.run_group_single_turn(
            problem=problem,
            env_plugin=self.env_plugin,
            cfg=self.config,
            group_id=group_id,
        )
        if len(records) < self.config.min_valid_group_size:
            return None

        if self.env_plugin.group_grader is not None:
            adjusted = self.env_plugin.group_grader.grade_group(problem, records)
            for rec, r_val in zip(records, adjusted, strict=True):
                rec.reward = float(r_val)

        advantages = self.algorithm.advantage_estimator.compute(records)
        scalar_advs: list[float] = []
        for rec, adv in zip(records, advantages, strict=True):
            rec.advantage = adv
            if isinstance(adv, np.ndarray):
                scalar_advs.append(float(adv.mean()) if adv.size else 0.0)
            else:
                scalar_advs.append(float(adv))

        is_zero_var = all(abs(a) < 1e-12 for a in scalar_advs)
        if is_zero_var and self.config.drop_zero_variance_groups:
            return GroupResult(
                group_id=records[0].group_id,
                problem_id=problem.problem_id,
                rollout_refs=[],
                rewards=[r.reward for r in records],
                advantages=scalar_advs,
                min_policy_version=None,
                max_policy_version=None,
                skipped_zero_variance=True,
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
        )
