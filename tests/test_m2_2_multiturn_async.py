"""M2-2 Layer 1 tests: multi-turn TITO, unified PREEMPTED resume, AsyncController, and Qwen3-0.6B E2E."""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import subprocess
import time
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
import torch
from torch import nn
import torch.nn.functional as F

from sparrl.core.client import HttpRolloutClient, RolloutClient
from sparrl.core.controller import AsyncController, CurriculumSampler
from sparrl.core.learner import Learner, LearnerConfig, SafetensorsWeightPublisher
from sparrl.core.ops import RuntimeConfig
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import InMemoryRolloutStore
from sparrl.core.types import (
    LossOutput,
    ProblemSpec,
    RolloutRecord,
    SequenceBatch,
    SequencePacker,
)
from sparrl.models.qwen import QwenModelAdapter
from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.algos.score_centering import build_score_centering_grpo
from sparrl.plugins.base import (
    AdvantageEstimator,
    AlgorithmPlugin,
    DataRequirements,
    EnvAdapter,
    EnvPlugin,
    ModelAdapter,
    PerRolloutGrader,
    PolicyLoss,
    RecordEnricher,
    StepResult,
)
from sparrl.protocol.tito import (
    BranchOutput,
    FinishReason,
    GenerateReq,
    GenerateResp,
    PauseMode,
    TokenVersionSpan,
    WeightSyncReport,
)

MODEL_DIR = Path("/home/kevin/ai-infra/models/Qwen3-0.6B")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")


def _mk_branch(
    rid: str,
    toks: list[int],
    reason: FinishReason,
    policy_version: int = 0,
    *,
    with_top_k: bool = True,
) -> BranchOutput:
    r = len(toks)
    versions = (
        [TokenVersionSpan(start_offset=0, length=r, policy_version=policy_version)]
        if r > 0
        else []
    )
    if with_top_k and r > 0:
        ids = np.array([[tok, tok + 1] for tok in toks], dtype="<i4").tobytes()
        vals = np.array([[-0.4, -1.2] for _ in toks], dtype="<f4").tobytes()
        sup = np.zeros((r,), dtype=np.uint8).tobytes()
        return BranchOutput(
            rollout_id=rid,
            output_token_ids=list(toks),
            sampling_logprobs=[-0.4] * r,
            token_versions=versions,
            finish_reason=reason,
            top_logprob_k=2,
            top_logprob_ids=ids,
            top_logprob_vals=vals,
            support_complete=sup,
        )
    return BranchOutput(
        rollout_id=rid,
        output_token_ids=list(toks),
        sampling_logprobs=[-0.4] * r,
        token_versions=versions,
        finish_reason=reason,
    )


class _ScriptedClient(RolloutClient):
    """Deterministic fake client returning queued GenerateResps and logging all requests."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[GenerateReq] = []
        self.synced_versions: list[int] = []

    async def generate(self, req: GenerateReq) -> GenerateResp:
        self.requests.append(req)
        return await self._handler(req)

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> WeightSyncReport:
        self.synced_versions.append(target_version)
        return WeightSyncReport(
            ok=True,
            target_version=target_version,
            global_version=target_version,
            dispatch_locked=False,
            resumed_replicas=["r0"],
            failed_replicas={},
            drained_preempted_ids=[],
            undrained_preempted_ids=[],
        )

    async def health(self) -> dict[str, Any]:
        ver = self.synced_versions[-1] if self.synced_versions else 0
        return {"global_policy_version": ver, "dispatch_locked": False}

    async def close(self) -> None:
        return None


class _FixedTracebackEnvAdapter(EnvAdapter):
    """Lightweight 2-turn test environment returning a fixed traceback on turn 0."""

    def __init__(self, feedback_text: str, done_on_step: int = 2) -> None:
        self.feedback_text = feedback_text
        self.done_on_step = done_on_step
        self.resets = 0
        self.closes = 0
        self.steps_seen: list[str] = []

    async def reset(self, problem: ProblemSpec) -> dict[str, Any]:
        self.resets += 1
        return {"problem_id": problem.problem_id, "step": 0}

    async def step(self, state: Any, action_text: str) -> StepResult:
        state["step"] += 1
        self.steps_seen.append(action_text)
        if state["step"] >= self.done_on_step:
            return StepResult(observation="", done=True)
        return StepResult(observation=self.feedback_text, done=False)

    async def close(self, state: Any) -> None:
        self.closes += 1


class _SimpleTokenGrader(PerRolloutGrader):
    def __init__(self, fn) -> None:
        self._fn = fn

    def grade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        return float(self._fn(problem, response_text, response_token_ids))


class _TinyModelAdapter(ModelAdapter):
    """Minimal differentiable linear model on CPU for fast unit testing."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 8) -> None:
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        return self.emb(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.head(hidden_states).float()

    def export_safetensors(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"stub")
        return output_path

    def parameters(self):
        yield from self.emb.parameters()
        yield from self.head.parameters()

    def train(self, mode: bool = True) -> Any:
        self.emb.train(mode)
        self.head.train(mode)
        return self


@pytest.mark.asyncio
async def test_multi_turn_tito_preempted_resume_and_global_version_offsets() -> None:
    """Two-turn TITO with mid-turn PREEMPTED (v0 -> v1) preserves exact token IDs,
    loss_mask=0 on prompt/observation, global TokenVersionSpan offsets, and close() cleanup."""
    prompt = [1, 2, 3]
    obs_tokens = [90, 91, 92]
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env_adapter = _FixedTracebackEnvAdapter("TRACEBACK", done_on_step=2)

    graded_payloads: list[list[int]] = []
    env_plugin = EnvPlugin(
        name="fixed_tb",
        env_adapter=env_adapter,
        per_rollout_grader=_SimpleTokenGrader(
            lambda _p, _t, toks: (graded_payloads.append(list(toks)) or 1.0)
            if toks == [20, 21]
            else (graded_payloads.append(list(toks)) or 0.0)
        ),
    )

    call_idx = 0

    async def _handler(req: GenerateReq) -> GenerateResp:
        nonlocal call_idx
        call_idx += 1
        if req.n == 2:
            # Initial n=2: b0 gets non-empty PREEMPTED at v0; b1 completes turn 0 at v0.
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[
                    _mk_branch(req.rollout_ids[0], [10, 11], FinishReason.PREEMPTED, policy_version=0),
                    _mk_branch(req.rollout_ids[1], [15, 16], FinishReason.STOP, policy_version=0),
                ],
            )
        rid = req.rollout_ids[0]
        if "-r1" in rid:
            # Resumed b0 turn 0 after weight sync to v1: token_ids must include prompt + [10, 11].
            assert req.token_ids == [1, 2, 3, 10, 11]
            assert req.sampling_params.max_new_tokens == 4  # 6 - 2 generated so far
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(rid, [12], FinishReason.STOP, policy_version=1)],
            )
        if "-t1" in rid:
            # Turn 1 for either branch: must end with obs_tokens and not re-tokenize model outputs.
            assert req.token_ids[-3:] == obs_tokens
            out = [20, 21] if "b0" in rid else [22, 23]
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(rid, out, FinishReason.STOP, policy_version=1)],
            )
        raise AssertionError(f"Unexpected request: {req}")

    client = _ScriptedClient(_handler)
    worker = RolloutWorker(
        client=client,
        algorithm=algo,
        decode_fn=lambda ids: ",".join(str(x) for x in ids),
        encode_fn=lambda _text: list(obs_tokens),
        current_version_fn=lambda: 1,
    )
    cfg = RolloutConfig(
        group_size=2,
        min_valid_group_size=2,
        max_new_tokens=6,
        max_turns=2,
        max_total_tokens=64,
        max_staleness=1,
        resume_preempted=True,
        seeds=(11, 22),
    )
    store = InMemoryRolloutStore()
    pworker = ProblemWorker(worker, store, env_plugin, algo, cfg)
    prob = ProblemSpec(problem_id="p-mt", prompt_token_ids=prompt)

    group = await pworker.execute_problem(prob, group_id="g-mt")
    assert group is not None
    assert group.preempted_resumes == 1
    assert group.mean_turns == 2.0
    assert env_adapter.resets == 2 and env_adapter.closes == 2

    recs = store.get_batch(group.rollout_refs)
    rec_b0 = next(r for r in recs if r.rollout_id == "g-mt-b0")
    assert rec_b0.token_ids == [1, 2, 3, 10, 11, 12, 90, 91, 92, 20, 21]
    assert rec_b0.loss_mask == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1]
    assert rec_b0.turn_boundaries == [9, 11]
    assert (rec_b0.min_policy_version, rec_b0.max_policy_version) == (0, 1)
    assert [(s.start_offset, s.length, s.policy_version) for s in rec_b0.token_versions] == [
        (3, 2, 0),
        (5, 1, 1),
        (9, 2, 1),
    ]
    assert rec_b0.reward == 1.0
    assert graded_payloads == [[20, 21], [22, 23]] or graded_payloads == [[22, 23], [20, 21]]

    # SequencePacker Next-Token Shift must select strictly loss_mask == 1 tokens across both turns.
    batch = SequencePacker.pack([rec_b0])
    assert batch.active_indices.tolist() == [2, 3, 4, 8, 9]
    assert batch.active_target_ids.tolist() == [10, 11, 12, 20, 21]
    assert (batch.min_policy_version, batch.max_policy_version) == (0, 1)


@pytest.mark.asyncio
async def test_empty_preempted_checks_accumulated_history_and_fresh_retry() -> None:
    """Empty PREEMPTED retries when trajectory has no generated tokens yet, but discards
    immediately when accumulated history (v0) exceeds max_staleness."""
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env_plugin = EnvPlugin(
        name="simple",
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0),
    )
    learner_ver = {"v": 0}
    b0_calls = 0
    b1_calls = 0

    async def _handler(req: GenerateReq) -> GenerateResp:
        nonlocal b0_calls, b1_calls
        if req.n == 2:
            # b0: brand new empty PREEMPTED; b1: non-empty v0 PREEMPTED.
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[
                    _mk_branch(req.rollout_ids[0], [], FinishReason.PREEMPTED, policy_version=0),
                    _mk_branch(req.rollout_ids[1], [7, 8], FinishReason.PREEMPTED, policy_version=0),
                ],
            )
        rid = req.rollout_ids[0]
        if "b0" in rid:
            b0_calls += 1
            # Even with learner at v2 and max_staleness=1, fresh b0 had min_ver=None so it retries.
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(rid, [9], FinishReason.STOP, policy_version=2)],
            )
        if "b1" in rid:
            b1_calls += 1
            # Advance learner to v2 before returning an EMPTY PREEMPTED on b1!
            # b1 already holds v0 tokens, so cur_v(2) - min_ver(0) > max_staleness(1) -> must drop!
            learner_ver["v"] = 2
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(rid, [], FinishReason.PREEMPTED, policy_version=2)],
            )
        raise AssertionError(f"Unexpected req: {req}")

    client = _ScriptedClient(_handler)
    worker = RolloutWorker(
        client=client,
        algorithm=algo,
        decode_fn=lambda ids: str(ids),
        current_version_fn=lambda: learner_ver["v"],
    )
    cfg = RolloutConfig(
        group_size=2,
        min_valid_group_size=1,
        max_new_tokens=6,
        max_turns=1,
        max_staleness=1,
        resume_preempted=True,
    )
    prob = ProblemSpec(problem_id="p-empty", prompt_token_ids=[1, 2])
    records = await worker.run_group(prob, env_plugin, cfg, group_id="g-empty")

    assert [r.rollout_id for r in records] == ["g-empty-b0"]
    assert records[0].min_policy_version == 2
    assert b0_calls == 1
    assert b1_calls == 1  # Dropped right after the stale empty PREEMPTED; did NOT retry again!


@pytest.mark.asyncio
async def test_max_total_tokens_clamps_initial_resume_truncated_and_exact_fill_obs() -> None:
    """Enforce max_total_tokens on initial req, resume req, truncated obs (>), and exact-fill obs (==)."""
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    prob = ProblemSpec(problem_id="p-cap", prompt_token_ids=[1, 2, 3, 4])

    # 1. Prompt already at max_total_tokens must raise ValueError immediately.
    dummy_worker = RolloutWorker(
        client=_ScriptedClient(lambda _r: None),
        algorithm=algo,
        decode_fn=str,
        encode_fn=lambda _s: [99],
    )
    with pytest.raises(ValueError, match="No remaining token budget"):
        dummy_worker.build_generate_req(
            prob,
            "g0",
            ["g0-b0"],
            RolloutConfig(group_size=1, min_valid_group_size=1, max_new_tokens=4, max_total_tokens=4),
            0.0,
        )

    # 2. Exact-fill observation (len == max_total_tokens) must terminate cleanly without max_new_tokens=0.
    # prompt=4, max_total_tokens=10, max_new_tokens=8 -> initial req clamped to 6!
    # Turn 0 returns 2 tokens (total=6) -> obs returns 4 tokens -> total=10 == max_total_tokens -> STOP!
    async def _exact_fill_handler(req: GenerateReq) -> GenerateResp:
        assert req.sampling_params.max_new_tokens == 6  # min(8, 10 - 4)
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[_mk_branch(req.rollout_ids[0], [10, 11], FinishReason.STOP, policy_version=0)],
        )

    client_exact = _ScriptedClient(_exact_fill_handler)
    env_exact = EnvPlugin(
        name="exact_obs",
        env_adapter=_FixedTracebackEnvAdapter("OBS4", done_on_step=3),
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0),
    )
    worker_exact = RolloutWorker(
        client=client_exact,
        algorithm=algo,
        decode_fn=str,
        encode_fn=lambda _s: [80, 81, 82, 83],  # 4 tokens -> 4 + 2 + 4 == 10
    )
    recs_exact = await worker_exact.run_group(
        prob,
        env_exact,
        RolloutConfig(
            group_size=1,
            min_valid_group_size=1,
            max_new_tokens=8,
            max_turns=3,
            max_total_tokens=10,
        ),
        group_id="g-exact",
    )
    assert len(client_exact.requests) == 1  # Never issued a second request with max_new_tokens=0!
    assert len(recs_exact) == 1
    assert recs_exact[0].token_ids == [1, 2, 3, 4, 10, 11, 80, 81, 82, 83]
    assert recs_exact[0].loss_mask == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]

    # 3. Overflowing observation (>) truncates to remaining capacity and terminates without turn 1.
    # Also test PREEMPTED resume clamped to min(remaining_turn, remaining_total).
    async def _trunc_handler(req: GenerateReq) -> GenerateResp:
        if "-r1" not in req.rollout_ids[0]:
            assert req.sampling_params.max_new_tokens == 5  # min(8, 9 - 4)
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(req.rollout_ids[0], [10], FinishReason.PREEMPTED, policy_version=0)],
            )
        # Resume budget clamped to min(8-1=7, 9-5=4) == 4!
        assert req.sampling_params.max_new_tokens == 4
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[_mk_branch(req.rollout_ids[0], [11], FinishReason.STOP, policy_version=0)],
        )

    client_trunc = _ScriptedClient(_trunc_handler)
    env_trunc = EnvPlugin(
        name="trunc_obs",
        env_adapter=_FixedTracebackEnvAdapter("OBS6", done_on_step=3),
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0),
    )
    worker_trunc = RolloutWorker(
        client=client_trunc,
        algorithm=algo,
        decode_fn=str,
        encode_fn=lambda _s: [70, 71, 72, 73, 74, 75],  # 6 tokens, only 3 remaining (9 - 6)
    )
    recs_trunc = await worker_trunc.run_group(
        prob,
        env_trunc,
        RolloutConfig(
            group_size=1,
            min_valid_group_size=1,
            max_new_tokens=8,
            max_turns=3,
            max_total_tokens=9,
            resume_preempted=True,
        ),
        group_id="g-trunc",
    )
    assert len(client_trunc.requests) == 2  # Initial + 1 resume; zero turn-1 request after truncation.
    assert len(recs_trunc) == 1
    assert recs_trunc[0].token_ids == [1, 2, 3, 4, 10, 11, 70, 71, 72]
    assert recs_trunc[0].loss_mask == [0, 0, 0, 0, 1, 1, 0, 0, 0]


@pytest.mark.asyncio
async def test_staged_extras_validation_and_offline_none_sampling_logprobs() -> None:
    """Distinguish required_rollout_extras from required_train_extras (post-enricher)
    and allow sampling_logprobs=None for offline training while rejecting it for online algos."""

    class _DummyEnricher(RecordEnricher):
        async def enrich(self, records: list[RolloutRecord]) -> None:
            for rec in records:
                r = sum(rec.loss_mask)
                rec.extras["post_scores"] = np.full((r,), -0.25, dtype=np.float32)

    class _DummyLoss(PolicyLoss):
        def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
            lp = F.log_softmax(logits, dim=-1).gather(-1, batch.active_target_ids.unsqueeze(-1)).squeeze(-1)
            return LossOutput(loss=-lp.mean(), metrics={"dummy": 1.0})

    class _NullAdv(AdvantageEstimator):
        def compute(self, records: list[RolloutRecord]) -> list[float | np.ndarray]:
            return [1.0 for _ in records]

    # 1. Enriched algorithm: RolloutWorker must NOT fail on required_train_extras before enricher runs!
    algo_enriched = AlgorithmPlugin(
        name="enriched_test",
        data_requirements=DataRequirements(
            requires_online_rollout=True,
            require_sampling_logprobs=True,
            required_rollout_extras=(),
            required_train_extras=("post_scores",),
        ),
        record_enricher=_DummyEnricher(),
        advantage_estimator=GRPOAdvantage(),
        policy_loss=_DummyLoss(),
    )

    async def _plain_handler(req: GenerateReq) -> GenerateResp:
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[
                _mk_branch(req.rollout_ids[0], [5, 6], FinishReason.STOP, with_top_k=False),
                _mk_branch(req.rollout_ids[1], [7, 8], FinishReason.STOP, with_top_k=False),
            ],
        )

    store = InMemoryRolloutStore()
    env = EnvPlugin(name="e", per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0))
    pw = ProblemWorker(
        rollout_worker=RolloutWorker(_ScriptedClient(_plain_handler), algo_enriched, str),
        store=store,
        env_plugin=env,
        algorithm=algo_enriched,
        config=RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    group = await pw.execute_problem(ProblemSpec(problem_id="p-enr", prompt_token_ids=[1, 2]))
    assert group is not None and len(group.rollout_refs) == 2

    model = _TinyModelAdapter()
    learner = Learner(model, algo_enriched, store, device="cpu", config=LearnerConfig(learning_rate=1e-2))
    metrics = learner.train_step(group.rollout_refs)
    assert metrics.param_delta_norm > 0.0

    # Missing required_train_extras without enricher must fail cleanly in ProblemWorker.
    algo_missing = AlgorithmPlugin(
        name="missing_train_extra",
        data_requirements=DataRequirements(
            required_rollout_extras=(),
            required_train_extras=("post_scores",),
        ),
        record_enricher=None,
        advantage_estimator=GRPOAdvantage(),
        policy_loss=_DummyLoss(),
    )
    pw_bad = ProblemWorker(
        rollout_worker=RolloutWorker(_ScriptedClient(_plain_handler), algo_missing, str),
        store=InMemoryRolloutStore(),
        env_plugin=env,
        algorithm=algo_missing,
        config=RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    with pytest.raises(RuntimeError, match="requires train extras"):
        await pw_bad.execute_problem(ProblemSpec(problem_id="p-miss", prompt_token_ids=[1, 2]))

    # 2. Offline record with sampling_logprobs=None: accepted by Store/Packer/offline Learner, rejected by online Learner.
    offline_rec = RolloutRecord(
        rollout_id="off-1",
        group_id="g-off",
        problem_id="p-off",
        parent_rollout_id=None,
        token_ids=[1, 2, 3, 4],
        loss_mask=[0, 0, 1, 1],
        sampling_logprobs=None,
        token_versions=[],
        finish_reason="STOP",
        reward=1.0,
        rollout_start_ts=0.0,
        advantage=1.0,
    )
    off_store = InMemoryRolloutStore()
    ref = off_store.put(offline_rec)
    batch = SequencePacker.pack(off_store.get_batch([ref]))
    assert batch.active_sampling_logprobs is None
    assert batch.active_target_ids.tolist() == [3, 4]

    algo_offline = AlgorithmPlugin(
        name="offline_ce",
        data_requirements=DataRequirements(
            requires_online_rollout=False,
            require_sampling_logprobs=False,
        ),
        advantage_estimator=_NullAdv(),
        policy_loss=_DummyLoss(),
    )
    off_learner = Learner(_TinyModelAdapter(), algo_offline, off_store, device="cpu")
    off_metrics = off_learner.train_step([ref])
    assert off_metrics.zero_staleness_logprob_abs_diff_mean is None
    assert off_metrics.param_delta_norm > 0.0

    # Online algorithm must reject sampling_logprobs=None at Learner.train_step().
    ref2 = off_store.put(offline_rec)
    online_learner = Learner(
        _TinyModelAdapter(),
        build_score_centering_grpo(top_k_logprobs=2),
        off_store,
        device="cpu",
    )
    with pytest.raises(ValueError, match="requires sampling_logprobs"):
        online_learner.train_step([ref2])


@pytest.mark.asyncio
async def test_async_controller_livelock_validation_and_nonblocking_event_loop(
    tmp_path: Path,
) -> None:
    """Validate weight_sync_interval <= max_staleness + 1 and prove Producer continues
    receiving responses on the event loop while Learner.train_step() blocks in worker thread."""
    with pytest.raises(ValueError, match="livelock"):
        RuntimeConfig(max_staleness=0, weight_sync_interval=2).validate()
    RuntimeConfig(max_staleness=1, weight_sync_interval=2).validate()

    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env = EnvPlugin(
        name="async_env",
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, toks: 1.0 if toks[0] == 5 else 0.0),
    )

    train_window: list[tuple[float, float]] = []
    generate_timestamps: list[float] = []

    class _SlowLearner(Learner):
        def train_step(self, rollout_refs):
            t0 = time.monotonic()
            time.sleep(0.25)  # Synchronous blocking work in worker thread
            res = super().train_step(rollout_refs)
            t1 = time.monotonic()
            train_window.append((t0, t1))
            return res

    async def _fast_handler(req: GenerateReq) -> GenerateResp:
        await asyncio.sleep(0.03)
        generate_timestamps.append(time.monotonic())
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[
                _mk_branch(req.rollout_ids[0], [5, 6], FinishReason.STOP, policy_version=0),
                _mk_branch(req.rollout_ids[1], [7, 8], FinishReason.STOP, policy_version=0),
            ],
        )

    client = _ScriptedClient(_fast_handler)
    store = InMemoryRolloutStore()
    rcfg = RuntimeConfig(
        max_inflight_problems=2,
        ready_queue_watermark=4,
        groups_per_step=1,
        group_size=2,
        min_valid_group_size=2,
        max_staleness=4,
        weight_sync_interval=1,
    )
    pw = ProblemWorker(
        rollout_worker=RolloutWorker(client, algo, str),
        store=store,
        env_plugin=env,
        algorithm=algo,
        config=RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    learner = _SlowLearner(
        _TinyModelAdapter(),
        algo,
        store,
        device="cpu",
        config=LearnerConfig(learning_rate=1e-2),
    )
    publisher = SafetensorsWeightPublisher(tmp_path / "exports")
    controller = AsyncController(
        curriculum=CurriculumSampler([ProblemSpec(problem_id="p0", prompt_token_ids=[1, 2, 3])]),
        problem_worker=pw,
        learner=learner,
        client=client,
        publisher=publisher,
        runtime_config=rcfg,
    )
    try:
        step_results = await controller.run(num_steps=2)
    finally:
        controller.close()

    assert len(step_results) == 2
    assert client.synced_versions == [1, 2]
    assert len(store) == 0  # Zero store leaks on async teardown!

    # Prove event loop stayed unblocked: at least one Producer response completed INSIDE train_step().
    overlapped = any(
        t0 < gen_ts < t1 for (t0, t1) in train_window for gen_ts in generate_timestamps
    )
    assert overlapped, (
        f"Expected producer responses during blocking train_step; "
        f"train_window={train_window}, generate_timestamps={generate_timestamps}"
    )


@pytest.mark.asyncio
async def test_request_hook_does_not_inflate_preempted_continuation_budget() -> None:
    """Turn budget set by RequestHook on turn's first request must not be reset on PREEMPTED resume."""
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env_plugin = EnvPlugin(
        name="hook_budget",
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0),
    )
    seen_budgets: list[int] = []

    async def _handler(req: GenerateReq) -> GenerateResp:
        seen_budgets.append(req.sampling_params.max_new_tokens)
        if len(seen_budgets) == 1:
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[_mk_branch(req.rollout_ids[0], [10, 11], FinishReason.PREEMPTED, policy_version=0)],
            )
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[
                _mk_branch(req.rollout_ids[0], [12, 13, 14, 15], FinishReason.LENGTH, policy_version=1)
            ],
        )

    client = _ScriptedClient(_handler)
    worker = RolloutWorker(
        client=client,
        algorithm=algo,
        decode_fn=str,
        request_hook=lambda _prob, _ctx: {"max_new_tokens": 6},
        current_version_fn=lambda: 1,
    )
    cfg = RolloutConfig(
        group_size=1,
        min_valid_group_size=1,
        max_new_tokens=10,
        max_turns=1,
        max_total_tokens=64,
        max_staleness=2,
        resume_preempted=True,
    )
    records = await worker.run_group(
        ProblemSpec(problem_id="p-hook", prompt_token_ids=[1, 2, 3]),
        env_plugin,
        cfg,
        group_id="g-hook",
    )
    assert seen_budgets == [6, 4]
    assert len(records) == 1
    assert sum(records[0].loss_mask) == 6


@pytest.mark.asyncio
async def test_tool_concurrency_semaphore_shared_across_concurrent_groups() -> None:
    """Two concurrent run_group() calls on the same RolloutWorker must share max_concurrent_tools."""
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    active = 0
    peak = 0

    class _SlowToolEnv(EnvAdapter):
        async def reset(self, problem: ProblemSpec) -> dict[str, Any]:
            return {"step": 0}

        async def step(self, state: Any, action_text: str) -> StepResult:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.05)
            finally:
                active -= 1
            state["step"] += 1
            return StepResult(observation="OBS", done=state["step"] >= 2)

        async def close(self, state: Any) -> None:
            return None

    async def _handler(req: GenerateReq) -> GenerateResp:
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[_mk_branch(rid, [5, 6], FinishReason.STOP, policy_version=0) for rid in req.rollout_ids],
        )

    worker = RolloutWorker(
        client=_ScriptedClient(_handler),
        algorithm=algo,
        decode_fn=str,
        encode_fn=lambda _s: [90],
    )
    env_plugin = EnvPlugin(
        name="slow_tool",
        env_adapter=_SlowToolEnv(),
        per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 1.0),
    )
    cfg = RolloutConfig(
        group_size=1,
        min_valid_group_size=1,
        max_new_tokens=4,
        max_turns=2,
        max_concurrent_tools=1,
    )
    prob = ProblemSpec(problem_id="p-sem", prompt_token_ids=[1, 2])
    r1, r2 = await asyncio.gather(
        worker.run_group(prob, env_plugin, cfg, group_id="g-sem-1"),
        worker.run_group(prob, env_plugin, cfg, group_id="g-sem-2"),
    )
    assert len(r1) == 1 and len(r2) == 1
    assert peak == 1


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_for_server(
    client: HttpRolloutClient, proc: subprocess.Popen, timeout_sec: float = 90.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    last_health: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise RuntimeError(
                f"Inference HTTP server exited early (rc={proc.returncode}).\n"
                f"stdout:\n{out}\nstderr:\n{err}"
            )
        try:
            health = await client.health()
            last_health = health
            if (
                health.get("global_policy_version") == 0
                and not health.get("dispatch_locked", True)
            ):
                return health
        except Exception as exc:
            last_err = exc
        await asyncio.sleep(0.5)
    raise RuntimeError(
        f"Timed out waiting for inference HTTP server: last_health={last_health}, last_err={last_err}"
    )


@pytest.mark.asyncio
async def test_m2_2_qwen3_06b_multiturn_tito_midflight_weight_sync_and_async_loop(
    tmp_path: Path,
) -> None:
    """Real 12GB RTX E2E Layer 1 closure:
    Phase A: 2-turn TITO on Qwen3-0.6B -> trigger real mid-flight weight sync v0->v1 ->
             preserve v0/v1 TokenVersionSpan offsets across PREEMPTED resume + fixed traceback ->
             Learner update (v1->v2).
    Phase B: 2 live AsyncController steps (v2->v3->v4) with 2-turn rollouts & non-blocking thread."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Qwen3-0.6B E2E test")
    if not MODEL_DIR.exists():
        pytest.skip(f"Local Qwen3-0.6B weights not found at {MODEL_DIR}")
    if not ROLLINFER_PYTHON.exists():
        pytest.skip(f"Inference server Python not found at {ROLLINFER_PYTHON}")

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_cmd = [
        str(ROLLINFER_PYTHON),
        "-m",
        "rollinfer.gateway.serve",
        "--model-dir",
        str(MODEL_DIR),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--page-size",
        "16",
        "--num-pages",
        "96",
        "--max-decode-batch-size",
        "16",
        "--ops-backend",
        "triton",
        "--attention-backend",
        "triton",
        "--disable-cuda-graph",
        "--ipc-dir",
        str(tmp_path / "ipc"),
    ]
    proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    client = HttpRolloutClient(base_url=base_url, timeout_sec=120.0)

    try:
        await _wait_for_server(client, proc, timeout_sec=90.0)
        tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        prompt_text = (
            "<|im_start|>user\nWrite a short Python function returning 42.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        feedback_text = (
            "<|im_end|>\n<|im_start|>user\n"
            "Traceback (most recent call last):\n"
            "  AssertionError: result != 42\n"
            "Fix the function.<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_ids = tokenizer.encode(prompt_text).ids
        feedback_ids = tokenizer.encode(feedback_text).ids

        model_adapter = QwenModelAdapter.from_pretrained(
            MODEL_DIR, device="cuda", dtype=torch.bfloat16
        )
        algorithm = build_score_centering_grpo(
            top_k_logprobs=128,
            is_mode="none",
            normalize_std=False,
            chunk_size=128,
        )

        from sparrl.plugins.base import GroupGrader

        class _DeterministicMixedGroupGrader(GroupGrader):
            """Guarantees mixed [1.0, 0.0, ...] rewards per group regardless of async interleaving."""

            def grade_group(self, problem: ProblemSpec, records: list[RolloutRecord]) -> list[float]:
                return [1.0 if (i % 2 == 0) else 0.0 for i in range(len(records))]

        env_adapter = _FixedTracebackEnvAdapter(feedback_text=feedback_text, done_on_step=2)
        env_plugin = EnvPlugin(
            name="m2_2_fixed_tb",
            env_adapter=env_adapter,
            per_rollout_grader=_SimpleTokenGrader(lambda _p, _t, _toks: 0.0),
            group_grader=_DeterministicMixedGroupGrader(),
        )
        store = InMemoryRolloutStore()
        learner = Learner(
            model_adapter=model_adapter,
            algorithm=algorithm,
            store=store,
            device="cuda",
            config=LearnerConfig(
                learning_rate=2e-2,
                optimizer_type="sgd",
                max_grad_norm=1.0,
                logprob_diag_chunk_size=128,
                track_param_delta=True,
            ),
            initial_policy_version=0,
        )
        publisher = SafetensorsWeightPublisher(export_dir=tmp_path / "exports")
        rollout_worker = RolloutWorker(
            client=client,
            algorithm=algorithm,
            decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            encode_fn=lambda text: tokenizer.encode(text).ids,
            current_version_fn=lambda: learner.policy_version,
        )
        problem = ProblemSpec(
            problem_id="m2-2-p0",
            prompt_token_ids=prompt_ids,
            prompt_text=prompt_text,
        )

        # Phase A: Start a 2-turn group at v0, wait until engine is actively decoding, then
        # trigger real mid-flight weight sync to v1 so branches PREEMPT mid-generation and resume at v1.
        cfg_phase_a = RolloutConfig(
            group_size=4,
            min_valid_group_size=4,
            max_new_tokens=48,
            max_turns=2,
            max_total_tokens=256,
            max_staleness=2,
            resume_preempted=True,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seeds=(201, 202, 203, 204),
            deterministic=True,
        )
        pworker = ProblemWorker(rollout_worker, store, env_plugin, algorithm, cfg_phase_a)
        v1_path = model_adapter.export_safetensors(tmp_path / "exports" / "weights_v1.safetensors")

        rollout_task = asyncio.create_task(pworker.execute_problem(problem, group_id="m2-2-midflight"))

        # Wait until RollInfer has active running branches so PAUSE triggers real non-empty PREEMPTED.
        saw_running = False
        wait_deadline = time.monotonic() + 15.0
        while time.monotonic() < wait_deadline:
            health = await client.health()
            replicas = health.get("replicas", {})
            if any(r.get("running_reqs", 0) > 0 for r in replicas.values()):
                saw_running = True
                break
            await asyncio.sleep(0.01)
        assert saw_running, "Expected RollInfer replica to enter running state during Turn 0"

        # Let a few decode tokens emit at v0 before preempting with real weight sync to v1.
        await asyncio.sleep(0.12)
        sync_v1 = await publisher.sync_exported(
            exported_path=v1_path, client=client, target_version=1
        )
        assert sync_v1.ok and sync_v1.global_version == 1
        learner.policy_version = 1

        group_a = await rollout_task
        assert group_a is not None and len(group_a.rollout_refs) == 4
        assert group_a.preempted_resumes >= 1
        assert group_a.mean_turns == 2.0

        recs_a = store.get_batch(group_a.rollout_refs)
        saw_mixed_v0_v1 = False
        for rec in recs_a:
            assert len(rec.turn_boundaries) == 2
            # Verify prompt and observation regions have loss_mask == 0 and no re-tokenization occurred.
            assert rec.loss_mask[: len(prompt_ids)] == [0] * len(prompt_ids)
            turn0_end = rec.turn_boundaries[0]
            obs_start = turn0_end - len(feedback_ids)
            assert rec.token_ids[obs_start:turn0_end] == feedback_ids
            assert rec.loss_mask[obs_start:turn0_end] == [0] * len(feedback_ids)
            assert any(m == 1 for m in rec.loss_mask[len(prompt_ids) : obs_start])
            assert any(m == 1 for m in rec.loss_mask[turn0_end:])
            if rec.min_policy_version == 0 and rec.max_policy_version == 1:
                saw_mixed_v0_v1 = True
        assert saw_mixed_v0_v1, (
            f"Expected at least one branch spanning v0 and v1 across PREEMPTED resume, "
            f"got versions={[(r.min_policy_version, r.max_policy_version) for r in recs_a]}"
        )

        # Run real Learner update on the mixed-version 2-turn group (v1 -> v2) and sync v2.
        metrics_a = learner.train_step(group_a.rollout_refs)
        assert metrics_a.policy_version_before == 1 and metrics_a.policy_version_after == 2
        assert metrics_a.mean_turns == 2.0
        assert metrics_a.max_staleness_observed == 1
        assert metrics_a.param_delta_norm > 0.0
        assert len(store) == 0

        _, sync_v2 = await publisher.publish(
            model_adapter=model_adapter, client=client, target_version=2
        )
        assert sync_v2.ok and sync_v2.global_version == 2

        # Phase B: Live AsyncController for 2 steps (v2 -> v3 -> v4) with 2-turn rollouts.
        cfg_phase_b = RolloutConfig(
            group_size=2,
            min_valid_group_size=2,
            max_new_tokens=16,
            max_turns=2,
            max_total_tokens=256,
            max_staleness=2,
            resume_preempted=True,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seeds=(301, 302),
            deterministic=True,
        )
        pworker_b = ProblemWorker(rollout_worker, store, env_plugin, algorithm, cfg_phase_b)
        async_ctrl = AsyncController(
            curriculum=CurriculumSampler([problem]),
            problem_worker=pworker_b,
            learner=learner,
            client=client,
            publisher=publisher,
            runtime_config=RuntimeConfig(
                max_inflight_problems=2,
                ready_queue_watermark=3,
                groups_per_step=1,
                group_size=2,
                min_valid_group_size=2,
                max_staleness=2,
                weight_sync_interval=1,
            ),
        )
        try:
            async_steps = await async_ctrl.run(num_steps=2)
        finally:
            async_ctrl.close()

        assert len(async_steps) == 2
        assert async_steps[0].sync_report is not None and async_steps[0].sync_report.global_version == 3
        assert async_steps[1].sync_report is not None and async_steps[1].sync_report.global_version == 4
        assert all(s.metrics.mean_turns == 2.0 for s in async_steps)
        assert all(s.metrics.param_delta_norm > 0.0 for s in async_steps)
        assert len(store) == 0

        print(
            f"\n[M2-2 Layer 1 E2E] phase_a_resumes={group_a.preempted_resumes}, "
            f"phase_a_delta={metrics_a.param_delta_norm:.4f}, "
            f"async_v3_delta={async_steps[0].metrics.param_delta_norm:.4f}, "
            f"async_v4_delta={async_steps[1].metrics.param_delta_norm:.4f}"
        )
    finally:
        await client.close()
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
