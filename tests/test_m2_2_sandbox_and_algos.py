"""M2-2 Layer 3 tests: PythonSandboxEnv OS isolation, algorithm plugin matrix, and core decoupling."""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sparrl.core.client import RolloutClient
from sparrl.core.learner import Learner, LearnerConfig
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import DiskRolloutStore, InMemoryRolloutStore
from sparrl.core.types import ProblemSpec, RolloutRecord, SequenceBatch, SequencePacker
from sparrl.models.qwen import QwenConfig, QwenForCausalLM, QwenModelAdapter
import sparrl.plugins  # noqa: F401 - ensure all built-in plugins register
from sparrl.plugins.algos.opd import LocalModelTeacherScorer, build_opd
from sparrl.plugins.algos.ppo_clip import PPOClipLoss, build_dapo, build_grpo_clip
from sparrl.plugins.algos.score_centering import build_score_centering_grpo
from sparrl.plugins.algos.sft import build_sft
from sparrl.plugins.base import ALGO_REGISTRY, ENV_REGISTRY, MODEL_REGISTRY
from sparrl.plugins.envs.python_sandbox import (
    PythonSandboxRunner,
    SandboxConfig,
    extract_python_code,
    make_python_sandbox_env,
)
from sparrl.plugins.envs.simple_verify import make_simple_verify_env
from sparrl.protocol.tito import (
    BranchOutput,
    FinishReason,
    GenerateReq,
    GenerateResp,
    PauseMode,
    TokenVersionSpan,
    WeightSyncReport,
)


def _tiny_qwen_adapter(seed: int = 13) -> QwenModelAdapter:
    torch.manual_seed(seed)
    cfg = QwenConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        qk_norm=True,
    )
    model = QwenForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.08)
    return QwenModelAdapter(model)


def _mk_branch(
    rid: str,
    toks: list[int],
    *,
    policy_version: int = 0,
    with_top_k: bool = False,
) -> BranchOutput:
    r = len(toks)
    versions = [TokenVersionSpan(start_offset=0, length=r, policy_version=policy_version)]
    if with_top_k:
        ids = np.array([[tok, (tok + 1) % 64] for tok in toks], dtype="<i4").tobytes()
        vals = np.array([[-0.5, -1.3] for _ in toks], dtype="<f4").tobytes()
        sup = np.zeros((r,), dtype=np.uint8).tobytes()
        return BranchOutput(
            rollout_id=rid,
            output_token_ids=list(toks),
            sampling_logprobs=[-0.5] * r,
            token_versions=versions,
            finish_reason=FinishReason.STOP,
            top_logprob_k=2,
            top_logprob_ids=ids,
            top_logprob_vals=vals,
            support_complete=sup,
        )
    return BranchOutput(
        rollout_id=rid,
        output_token_ids=list(toks),
        sampling_logprobs=[-0.5] * r,
        token_versions=versions,
        finish_reason=FinishReason.STOP,
    )


class _ScriptedClient(RolloutClient):
    def __init__(self, handler) -> None:
        self._handler = handler

    async def generate(self, req: GenerateReq) -> GenerateResp:
        return await self._handler(req)

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> WeightSyncReport:
        raise NotImplementedError

    async def health(self) -> dict[str, Any]:
        return {"global_policy_version": 0, "dispatch_locked": False}

    async def close(self) -> None:
        return None


def test_python_sandbox_bwrap_blocks_network_and_host_filesystem(tmp_path: Path) -> None:
    """Under default bwrap isolation, untrusted code cannot reach host/external network or host files."""
    if shutil.which("bwrap") is None:
        pytest.skip("bubblewrap (bwrap) not installed")

    runner = PythonSandboxRunner(SandboxConfig(timeout_sec=5.0, use_bwrap=True))

    # 1. Missing bwrap binary with use_bwrap=True must fail loudly rather than silently downgrade.
    bad_runner = PythonSandboxRunner(
        SandboxConfig(timeout_sec=2.0, use_bwrap=True, bwrap_path="/nonexistent/bwrap")
    )
    with pytest.raises(RuntimeError, match="requires bubblewrap"):
        bad_runner.run_code("print(1)")

    # 2. Block host filesystem read & write outside /work.
    host_secret = tmp_path / "host_secret.txt"
    host_secret.write_text("TOP_SECRET", encoding="utf-8")
    host_probe = tmp_path / "should_not_exist.txt"

    res_read = runner.run_code(f"open({str(host_secret)!r}).read()")
    assert not res_read.passed
    assert "TOP_SECRET" not in res_read.stdout and "TOP_SECRET" not in res_read.stderr

    res_write = runner.run_code(f"open({str(host_probe)!r}, 'w').write('pwned')")
    assert not res_write.passed
    assert not host_probe.exists()

    # 3. Block both host localhost listener and external IP via --unshare-net.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        host_port = int(srv.getsockname()[1])
        res_local_net = runner.run_code(
            f"import socket\ns = socket.create_connection(('127.0.0.1', {host_port}), timeout=1.0)\n"
        )
        assert not res_local_net.passed

    res_ext_net = runner.run_code(
        "import socket\ns = socket.create_connection(('1.1.1.1', 80), timeout=1.0)\n"
    )
    assert not res_ext_net.passed

    # 4. Normal scientific Python code (including numpy from read-only venv site-packages) succeeds.
    res_ok = runner.run_code(
        "import numpy as np\nassert int(np.sum(np.arange(5))) == 10\nprint('ok')\n"
    )
    assert res_ok.passed and "ok" in res_ok.stdout


def test_python_sandbox_timeout_kills_forked_process_tree(tmp_path: Path) -> None:
    """Timeout must kill the entire process tree (including forked grandchildren) in both modes."""
    # Mode A: use_bwrap=False verifies start_new_session + os.killpg directly on a forked grandchild.
    pid_file = tmp_path / "grandchild.pid"
    runner_sub = PythonSandboxRunner(SandboxConfig(timeout_sec=0.4, use_bwrap=False))
    res_sub = runner_sub.run_code(
        f"""
import os, time
pid = os.fork()
if pid == 0:
    with open({str(pid_file)!r}, "w") as f:
        f.write(str(os.getpid()))
    time.sleep(30)
else:
    time.sleep(30)
"""
    )
    assert res_sub.timed_out and not res_sub.passed
    if pid_file.exists():
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Give kernel a brief tick to finalize SIGKILL delivery.
        deadline = time.monotonic() + 1.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"Forked grandchild pid={grandchild_pid} survived timeout killpg!"

    # Mode B: use_bwrap=True with --unshare-pid kills even setsid-detached grandchildren cleanly.
    if shutil.which("bwrap") is not None:
        runner_bwrap = PythonSandboxRunner(SandboxConfig(timeout_sec=0.4, use_bwrap=True))
        t0 = time.monotonic()
        res_bwrap = runner_bwrap.run_code(
            """
import os, time
if os.fork() == 0:
    os.setsid()
    time.sleep(30)
time.sleep(30)
"""
        )
        elapsed = time.monotonic() - t0
        assert res_bwrap.timed_out and not res_bwrap.passed
        assert elapsed < 3.0


@pytest.mark.asyncio
async def test_python_sandbox_two_turn_debug_fix_loop() -> None:
    """Real 2-turn loop via RolloutWorker + PythonSandboxEnv:
    Turn 0 buggy code -> real AssertionError traceback -> Turn 1 fixed code -> hidden test reward 1.0."""
    if shutil.which("bwrap") is None:
        pytest.skip("bubblewrap (bwrap) not installed")

    env_plugin = make_python_sandbox_env(
        name="sandbox_debug_test",
        config=SandboxConfig(timeout_sec=5.0, use_bwrap=True),
    )
    algo = build_grpo_clip()

    # Map token lists <-> strings cleanly without needing a model tokenizer.
    buggy_code = "```python\ndef double(x):\n    return x + 1\n```"
    fixed_code = "```python\ndef double(x):\n    return x * 2\n```"
    still_buggy = "```python\ndef double(x):\n    return x + 2\n```"
    vocab_decode = {10: buggy_code, 20: fixed_code, 30: still_buggy}

    observed_feedbacks: list[str] = []

    def _encode_obs(obs: str) -> list[int]:
        observed_feedbacks.append(obs)
        return [50, 51]

    async def _handler(req: GenerateReq) -> GenerateResp:
        if req.n == 2:
            # Both branches start with buggy code on Turn 0.
            return GenerateResp(
                req_id=req.req_id,
                group_id=req.group_id,
                branches=[
                    _mk_branch(req.rollout_ids[0], [10]),
                    _mk_branch(req.rollout_ids[1], [10]),
                ],
            )
        rid = req.rollout_ids[0]
        # Turn 1: b0 fixes the bug; b1 stays buggy.
        assert req.token_ids[-2:] == [50, 51]
        tok = 20 if "b0" in rid else 30
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[_mk_branch(rid, [tok])],
        )

    assert extract_python_code(f"<think>hmm</think>\n{fixed_code}") == "def double(x):\n    return x * 2"

    store = InMemoryRolloutStore()
    worker = RolloutWorker(
        client=_ScriptedClient(_handler),
        algorithm=algo,
        decode_fn=lambda ids: "".join(vocab_decode.get(i, "") for i in ids),
        encode_fn=_encode_obs,
    )
    pworker = ProblemWorker(
        rollout_worker=worker,
        store=store,
        env_plugin=env_plugin,
        algorithm=algo,
        config=RolloutConfig(group_size=2, min_valid_group_size=2, max_turns=2, max_new_tokens=4),
    )
    prob = ProblemSpec(
        problem_id="double-prob",
        prompt_token_ids=[1, 2],
        metadata={
            "public_tests": "assert double(3) == 6, f'got {double(3)}'",
            "hidden_tests": "assert double(3) == 6\nassert double(10) == 20",
        },
    )
    group = await pworker.execute_problem(prob, group_id="g-sbx")
    assert group is not None
    assert group.mean_turns == 2.0
    assert len(observed_feedbacks) == 2
    assert all("AssertionError" in fb for fb in observed_feedbacks)
    recs = store.get_batch(group.rollout_refs)
    rewards_by_id = {r.rollout_id: r.reward for r in recs}
    assert rewards_by_id == {"g-sbx-b0": 1.0, "g-sbx-b1": 0.0}


@pytest.mark.asyncio
async def test_terminal_sandbox_grading_does_not_block_event_loop() -> None:
    """Terminal PythonSandboxGrader execution must run off the event loop so concurrent timers stay responsive."""
    env_plugin = make_python_sandbox_env(
        name="sandbox_nonblocking_grade",
        config=SandboxConfig(timeout_sec=5.0, use_bwrap=(shutil.which("bwrap") is not None)),
    )
    algo = build_grpo_clip()

    async def _handler(req: GenerateReq) -> GenerateResp:
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[_mk_branch(req.rollout_ids[0], [10])],
        )

    worker = RolloutWorker(
        client=_ScriptedClient(_handler),
        algorithm=algo,
        decode_fn=lambda _ids: "```python\nimport time\ntime.sleep(0.25)\n```",
    )
    prob = ProblemSpec(
        problem_id="slow-grade",
        prompt_token_ids=[1, 2],
        metadata={"hidden_tests": "assert True"},
    )
    cfg = RolloutConfig(group_size=1, min_valid_group_size=1, max_turns=1, max_new_tokens=4)

    t_start = time.monotonic()
    grade_task = asyncio.create_task(worker.run_group(prob, env_plugin, cfg, group_id="g-nb"))
    await asyncio.sleep(0.02)
    timer_elapsed = time.monotonic() - t_start
    records = await grade_task
    total_elapsed = time.monotonic() - t_start

    assert len(records) == 1 and records[0].reward == 1.0
    assert total_elapsed >= 0.22
    assert timer_elapsed < 0.12, (
        f"Terminal sandbox grading blocked the event loop: 20ms sleep took {timer_elapsed:.3f}s "
        f"(total={total_elapsed:.3f}s)"
    )


def test_ppo_clip_loss_matches_oracle_including_asymmetric_dapo_and_model_logprobs_tis() -> None:
    """Verify PPOClipLoss exact gradient parity vs dense oracle in both two-stage (model_logprobs)
    and default single-behavior (sampling_logprobs only) TIS modes."""
    torch.manual_seed(42)
    n, vocab = 6, 24
    logits_base = torch.randn(n, vocab, dtype=torch.float32) * 1.2
    target_ids = torch.randint(0, vocab, (n,), dtype=torch.int64)
    sampling_lp = F.log_softmax(logits_base + torch.randn_like(logits_base) * 0.4, dim=-1).gather(
        -1, target_ids.unsqueeze(-1)
    ).squeeze(-1)
    model_lp = F.log_softmax(logits_base + torch.randn_like(logits_base) * 0.2, dim=-1).gather(
        -1, target_ids.unsqueeze(-1)
    ).squeeze(-1)
    adv = torch.tensor([1.0, -1.2, 0.8, -0.5, 1.5, -0.7], dtype=torch.float32)

    # Case 1: Asymmetric DAPO bounds with separate model_logprobs + TIS (no ratio double-counting).
    batch_tis = SequenceBatch(
        rollout_ids=("r0",),
        input_ids=torch.zeros((n,), dtype=torch.int64),
        position_ids=torch.arange(n, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
        active_indices=torch.arange(n, dtype=torch.int64),
        active_target_ids=target_ids,
        active_sampling_logprobs=sampling_lp,
        active_advantages=adv,
        active_extras={"model_logprobs": model_lp},
        min_policy_version=0,
        max_policy_version=0,
    )
    loss_fn = PPOClipLoss(clip_low=0.2, clip_high=0.28, tis_clip=1.8, chunk_size=2)
    z_test = logits_base.clone().requires_grad_(True)
    out = loss_fn.compute(z_test, batch_tis)
    out.loss.backward()

    z_ref = logits_base.clone().requires_grad_(True)
    lp_ref = F.log_softmax(z_ref, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    ratio = (lp_ref - model_lp).clamp(-20, 20).exp()
    tis_w = (model_lp - sampling_lp).clamp(-20, 20).exp().clamp(max=1.8).detach()
    loss_ref = -(tis_w * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv)).mean()
    loss_ref.backward()

    assert torch.allclose(out.loss, loss_ref, atol=1e-6)
    assert z_test.grad is not None and z_ref.grad is not None
    assert torch.allclose(z_test.grad, z_ref.grad, atol=1e-5, rtol=1e-5)

    # Case 2: Default single-behavior path (sampling_logprobs only, NO model_logprobs) with ratio == 3.0.
    # tis_clip=2.0 must select the single-step TIS objective and differ strictly from PPO-Clip (tis_clip=None).
    train_lp_base = F.log_softmax(logits_base, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    sampling_lp_ratio3 = train_lp_base - math.log(3.0)
    batch_default = SequenceBatch(
        rollout_ids=("r0",),
        input_ids=torch.zeros((n,), dtype=torch.int64),
        position_ids=torch.arange(n, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
        active_indices=torch.arange(n, dtype=torch.int64),
        active_target_ids=target_ids,
        active_sampling_logprobs=sampling_lp_ratio3,
        active_advantages=adv,
        active_extras={},
        min_policy_version=0,
        max_policy_version=0,
    )
    z_ppo = logits_base.clone().requires_grad_(True)
    out_ppo = PPOClipLoss(clip_low=0.2, clip_high=0.28, tis_clip=None, chunk_size=2).compute(
        z_ppo, batch_default
    )
    out_ppo.loss.backward()

    z_default_tis = logits_base.clone().requires_grad_(True)
    out_default_tis = PPOClipLoss(
        clip_low=0.2, clip_high=0.28, tis_clip=2.0, chunk_size=2
    ).compute(z_default_tis, batch_default)
    out_default_tis.loss.backward()

    z_tis_ref = logits_base.clone().requires_grad_(True)
    lp_tis_ref = F.log_softmax(z_tis_ref, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    loss_tis_ref = -(torch.full_like(adv, 2.0) * adv * lp_tis_ref).mean()
    loss_tis_ref.backward()

    assert torch.allclose(out_default_tis.loss, loss_tis_ref, atol=1e-6)
    assert z_default_tis.grad is not None and z_tis_ref.grad is not None and z_ppo.grad is not None
    assert torch.allclose(z_default_tis.grad, z_tis_ref.grad, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out_default_tis.loss, out_ppo.loss, atol=1e-4)
    assert not torch.allclose(z_default_tis.grad, z_ppo.grad, atol=1e-4)
    assert abs(out_default_tis.metrics["ppo_tis_weight_mean"] - 2.0) < 1e-5
    assert abs(out_default_tis.metrics["ppo_clip_frac"] - 1.0) < 1e-5


@pytest.mark.asyncio
async def test_algorithm_plugin_matrix_switches_without_core_changes(
    tmp_path: Path,
) -> None:
    """Switch across score_centering_grpo(tis_clip), grpo_clip, dapo, opd, and sft
    through the exact same untouched sparrl/core/ pipeline."""
    prob = ProblemSpec(problem_id="p-algo", prompt_token_ids=[1, 2, 3])
    env_mixed = make_simple_verify_env(
        name="mixed_algo_env",
        custom_rule=lambda _p, _t, toks: 1.0 if toks[0] == 10 else 0.0,
    )

    async def _online_handler(req: GenerateReq) -> GenerateResp:
        need_k = req.sampling_params.return_top_logprobs > 0
        return GenerateResp(
            req_id=req.req_id,
            group_id=req.group_id,
            branches=[
                _mk_branch(req.rollout_ids[0], [10, 11, 12], with_top_k=need_k),
                _mk_branch(req.rollout_ids[1], [20, 21, 22], with_top_k=need_k),
            ],
        )

    # 1. Online algorithms: score_centering_grpo(tis_clip=2.0), grpo_clip, dapo, opd.
    teacher_adapter = _tiny_qwen_adapter(seed=999)
    teacher_scorer = LocalModelTeacherScorer(teacher_adapter, device="cpu", chunk_size=4)
    online_algos = [
        build_score_centering_grpo(top_k_logprobs=2, tis_clip=2.0, chunk_size=4),
        build_grpo_clip(tis_clip=1.5, chunk_size=4),
        build_dapo(chunk_size=4),
        build_opd(teacher_scorer=teacher_scorer, tis_clip=2.0, chunk_size=4),
    ]

    for algo in online_algos:
        store = InMemoryRolloutStore()
        student = _tiny_qwen_adapter(seed=17)
        pw = ProblemWorker(
            RolloutWorker(_ScriptedClient(_online_handler), algo, str),
            store,
            env_mixed,
            algo,
            RolloutConfig(group_size=2, min_valid_group_size=2),
        )
        group = await pw.execute_problem(prob)
        assert group is not None and len(group.rollout_refs) == 2

        learner = Learner(
            student,
            algo,
            store,
            device="cpu",
            config=LearnerConfig(learning_rate=1e-2, optimizer_type="sgd"),
        )
        metrics = learner.train_step(group.rollout_refs)
        assert metrics.param_delta_norm > 0.0, f"Algorithm {algo.name} failed to update weights"
        assert np.isfinite(metrics.loss)
        assert len(store) == 0

    # Verify OPD teacher == student parity produces zero advantage and zero gradient!
    same_model = _tiny_qwen_adapter(seed=55)
    same_teacher = LocalModelTeacherScorer(same_model, device="cpu", chunk_size=4)
    opd_same = build_opd(teacher_scorer=same_teacher, chunk_size=4)
    rec = RolloutRecord(
        rollout_id="opd-zero",
        group_id="g-opd",
        problem_id="p-opd",
        parent_rollout_id=None,
        token_ids=[1, 2, 10, 11],
        loss_mask=[0, 0, 1, 1],
        sampling_logprobs=np.zeros((2,), dtype=np.float32),
        token_versions=[TokenVersionSpan(start_offset=2, length=2, policy_version=0)],
        finish_reason="STOP",
        reward=0.0,
        rollout_start_ts=0.0,
    )
    assert opd_same.record_enricher is not None
    await opd_same.record_enricher.enrich([rec])
    rec.sampling_logprobs = rec.extras["teacher_logprobs"].copy()
    adv_zero = opd_same.advantage_estimator.compute([rec])[0]
    assert isinstance(adv_zero, np.ndarray) and np.allclose(adv_zero, 0.0, atol=1e-6)

    # 2. Offline SFT with sampling_logprobs=None via DiskRolloutStore -> Learner.train_step().
    sft_algo = build_sft(chunk_size=4)
    sft_store = DiskRolloutStore(tmp_path / "sft_store")
    sft_student = _tiny_qwen_adapter(seed=21)
    sft_rec = RolloutRecord(
        rollout_id="sft-offline-0",
        group_id="g-sft",
        problem_id="p-sft",
        parent_rollout_id=None,
        token_ids=[1, 2, 3, 10, 11, 12],
        loss_mask=[0, 0, 0, 1, 1, 1],
        sampling_logprobs=None,
        token_versions=[],
        finish_reason="STOP",
        reward=1.0,
        rollout_start_ts=0.0,
        advantage=1.0,
    )
    ref_sft = sft_store.put(sft_rec)
    sft_learner = Learner(
        sft_student,
        sft_algo,
        sft_store,
        device="cpu",
        config=LearnerConfig(learning_rate=5e-2, optimizer_type="sgd"),
    )

    # Verify SFTCrossEntropyLoss matches dense F.cross_entropy before stepping.
    batch_sft = SequencePacker.pack([sft_rec])
    with torch.no_grad():
        h = sft_student.forward_hidden(batch_sft.input_ids, batch_sft.position_ids, batch_sft.cu_seqlens)
        logits_sft = sft_student.compute_logits(h.index_select(0, batch_sft.active_indices))
        ref_ce = float(F.cross_entropy(logits_sft, batch_sft.active_target_ids).item())

    m_sft1 = sft_learner.train_step([ref_sft])
    assert abs(m_sft1.loss - ref_ce) < 1e-5
    assert m_sft1.zero_staleness_logprob_abs_diff_mean is None
    assert m_sft1.param_delta_norm > 0.0

    # A second SGD step on the same example must strictly reduce NLL.
    ref_sft2 = sft_store.put(sft_rec)
    m_sft2 = sft_learner.train_step([ref_sft2])
    assert m_sft2.loss < m_sft1.loss


@pytest.mark.asyncio
async def test_local_teacher_scorer_does_not_block_event_loop() -> None:
    """LocalModelTeacherScorer must offload blocking model forward off the asyncio event loop."""
    base_teacher = _tiny_qwen_adapter(seed=88)

    class _SlowTeacherAdapter(QwenModelAdapter):
        def forward_hidden(self, input_ids, position_ids, cu_seqlens):
            time.sleep(0.25)
            return super().forward_hidden(input_ids, position_ids, cu_seqlens)

    slow_teacher = _SlowTeacherAdapter(base_teacher.model)
    scorer = LocalModelTeacherScorer(slow_teacher, device="cpu", chunk_size=4)
    rec = RolloutRecord(
        rollout_id="opd-nb-0",
        group_id="g-opd-nb",
        problem_id="p-opd-nb",
        parent_rollout_id=None,
        token_ids=[1, 2, 10, 11],
        loss_mask=[0, 0, 1, 1],
        sampling_logprobs=np.array([-0.5, -0.5], dtype=np.float32),
        token_versions=[TokenVersionSpan(start_offset=2, length=2, policy_version=0)],
        finish_reason="STOP",
        reward=0.0,
        rollout_start_ts=0.0,
    )

    t0 = time.monotonic()
    score_task = asyncio.create_task(scorer.score_logprobs([rec]))
    await asyncio.sleep(0.02)
    timer_elapsed = time.monotonic() - t0
    lps = await score_task
    total_elapsed = time.monotonic() - t0

    assert len(lps) == 1 and lps[0].shape == (2,)
    assert total_elapsed >= 0.22
    assert timer_elapsed < 0.12, (
        f"LocalModelTeacherScorer blocked the event loop: 20ms sleep took {timer_elapsed:.3f}s "
        f"(total={total_elapsed:.3f}s)"
    )


def test_expanded_core_decoupling_and_full_plugin_registries() -> None:
    """Enforce M2-2 expanded zero-specialization scan across sparrl/core/ and verify registries."""
    sparrl_root = Path(__file__).resolve().parents[1] / "sparrl"
    for py_file in sparrl_root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import rollinfer" not in src and "from rollinfer" not in src, (
            f"Forbidden cross-repo import in {py_file}"
        )

    forbidden_core_terms = (
        "rollinfer",
        "score_centering",
        "ppo_clip",
        "opd",
        "teacher",
        "sft",
        "python_sandbox",
        "dory",
        "qwen",
    )
    for py_file in (sparrl_root / "core").rglob("*.py"):
        lowered = py_file.read_text(encoding="utf-8").lower()
        for term in forbidden_core_terms:
            assert term not in lowered, (
                f"Forbidden specialization term '{term}' found in core module {py_file.name}"
            )

    assert {"score_centering_grpo", "grpo_clip", "dapo", "opd", "sft"}.issubset(
        set(ALGO_REGISTRY.names())
    )
    assert {"simple_verify", "python_sandbox"}.issubset(set(ENV_REGISTRY.names()))
    assert "qwen" in MODEL_REGISTRY.names()
