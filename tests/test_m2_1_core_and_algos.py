"""Pure CPU unit tests for SparRL M2-1 core contracts, Score-Centering oracle, and isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sparrl.core.store import InMemoryRolloutStore
from sparrl.core.types import (
    RolloutRecord,
    SequenceBatch,
    SequencePacker,
    merge_branch_segment,
)
from sparrl.models.qwen import QwenConfig, QwenForCausalLM, QwenModelAdapter
from sparrl.plugins.algos.grpo import GRPOAdvantage
from sparrl.plugins.algos.score_centering import (
    ScoreCenteringLoss,
    build_is_weight_fn,
    topk_log_probs_from_logits,
)
from sparrl.plugins.base import ALGO_REGISTRY, ENV_REGISTRY, MODEL_REGISTRY
from sparrl.protocol.tito import BranchOutput, FinishReason, TokenVersionSpan


def _make_batch_for_sc(
    target_ids: torch.Tensor,
    sampling_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    head_ids: torch.Tensor,
    head_vals: torch.Tensor,
    support_complete: torch.Tensor,
) -> SequenceBatch:
    n = target_ids.shape[0]
    return SequenceBatch(
        rollout_ids=("r0",),
        input_ids=torch.zeros((n,), dtype=torch.int64),
        position_ids=torch.arange(n, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
        active_indices=torch.arange(n, dtype=torch.int64),
        active_target_ids=target_ids.long(),
        active_sampling_logprobs=sampling_logprobs.float(),
        active_advantages=advantages.float(),
        active_extras={
            "top_logprob_ids": head_ids.to(torch.int32),
            "top_logprob_vals": head_vals.float(),
            "support_complete": support_complete.to(torch.uint8),
        },
        min_policy_version=0,
        max_policy_version=0,
    )


def test_topk_log_probs_from_logits_matches_dense_forward_and_backward() -> None:
    torch.manual_seed(0)
    n, vocab = 9, 37
    logits_base = torch.randn(n, vocab, dtype=torch.float32) * 1.5
    # Include deliberate duplicate indices in the same row to verify scatter_add_ accuracy.
    token_ids = torch.randint(0, vocab, (n, 7), dtype=torch.int64)
    token_ids[:, 0] = token_ids[:, 1]
    grad_out = torch.randn(n, 7, dtype=torch.float32)

    z_ref = logits_base.clone().requires_grad_(True)
    y_ref = F.log_softmax(z_ref, dim=-1).gather(-1, token_ids)
    (y_ref * grad_out).sum().backward()

    for chunk_size in (1, 3, 16):
        z_test = logits_base.clone().requires_grad_(True)
        y_test = topk_log_probs_from_logits(z_test, token_ids, chunk_size=chunk_size)
        (y_test * grad_out).sum().backward()
        assert torch.allclose(y_test, y_ref, atol=1e-6, rtol=1e-6)
        assert z_test.grad is not None and z_ref.grad is not None
        assert torch.allclose(z_test.grad, z_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("is_mode", ["none", "tis", "mis"])
def test_score_centering_truncated_matches_reconstructed_q_hat_oracle(
    is_mode: str,
) -> None:
    """Truncated top-K gradients must match the dense full-vocab oracle built from q_hat."""
    torch.manual_seed(11)
    n, vocab, k = 6, 32, 8
    train_logits_raw = torch.randn(n, vocab, dtype=torch.float32) * 1.4
    sampler_logits = train_logits_raw + torch.randn(n, vocab, dtype=torch.float32) * 0.45
    q_logp_full = F.log_softmax(sampler_logits, dim=-1)
    q_full = q_logp_full.exp()
    head_vals, head_ids = torch.topk(q_logp_full, k=k, dim=-1, sorted=True)

    # Mix sampled tokens inside top-K (rows 0..2) and strictly outside top-K (rows 3..5).
    sampled_ids = torch.empty((n,), dtype=torch.int64)
    for i in range(n):
        if i < 3:
            sampled_ids[i] = head_ids[i, i % k]
        else:
            in_h = set(head_ids[i].tolist())
            outside = [v for v in range(vocab) if v not in in_h]
            sampled_ids[i] = outside[i]
    sampled_q_logp = q_logp_full.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
    advantages = torch.tensor([1.2, -0.8, 0.5, -1.5, 0.9, -0.3], dtype=torch.float32)
    sup_complete = torch.zeros((n,), dtype=torch.uint8)

    batch = _make_batch_for_sc(
        sampled_ids, sampled_q_logp, advantages, head_ids, head_vals, sup_complete
    )
    loss_fn = ScoreCenteringLoss(is_mode=is_mode, tis_clip=2.0, mis_bounds=(0.5, 2.5), chunk_size=2)
    z_sc = train_logits_raw.clone().requires_grad_(True)
    out_sc = loss_fn.compute(z_sc, batch)
    out_sc.loss.backward()

    # Independent dense full-vocab oracle reconstructing q_hat (Appendix A of arXiv:2609.20807).
    weight_fn = build_is_weight_fn(is_mode=is_mode, tis_clip=2.0, mis_bounds=(0.5, 2.5))
    z_oracle = train_logits_raw.clone().requires_grad_(True)
    p_logp_full = F.log_softmax(z_oracle, dim=-1)
    with torch.no_grad():
        p_full = p_logp_full.detach().exp()
        head_mask = torch.zeros((n, vocab), dtype=torch.bool)
        head_mask.scatter_(1, head_ids, True)
        p_mass = (p_full * head_mask).sum(dim=-1, keepdim=True)
        q_mass = (q_full * head_mask).sum(dim=-1, keepdim=True)
        rho = (1.0 - q_mass).clamp_min(1e-6) / (1.0 - p_mass).clamp_min(1e-6)
        q_hat = torch.where(head_mask, q_full, rho * p_full)
        w_full = weight_fn(p_full / q_hat.clamp_min(1e-30))
        w_sampled = weight_fn(
            (p_logp_full.detach().gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1) - sampled_q_logp).exp()
        )
        coeff_dense = q_hat * w_full

    sampled_p_logp = p_logp_full.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
    centering_dense = (coeff_dense * p_logp_full).sum(dim=-1)
    loss_oracle = (-advantages * (w_sampled * sampled_p_logp - centering_dense)).sum() / float(n)
    loss_oracle.backward()

    assert z_sc.grad is not None and z_oracle.grad is not None
    assert torch.allclose(z_sc.grad, z_oracle.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("is_mode", ["none", "tis", "mis"])
def test_score_centering_complete_support_and_constant_reward_zero_expected_gradient(
    is_mode: str,
) -> None:
    """Under complete distribution (K == V), gradients match dense true-q oracle AND
    expectation over t ~ q under constant non-zero advantage is strictly zero (bypassing GRPO)."""
    torch.manual_seed(23)
    vocab = 12
    z_base = torch.randn(1, vocab, dtype=torch.float32) * 1.3
    sampler_logits = z_base + torch.randn(1, vocab, dtype=torch.float32) * 0.6
    q_logp_full = F.log_softmax(sampler_logits, dim=-1)  # [1, V]
    q_full = q_logp_full.exp()[0]  # [V]
    head_vals, head_ids = torch.topk(q_logp_full, k=vocab, dim=-1, sorted=True)

    loss_fn = ScoreCenteringLoss(is_mode=is_mode, tis_clip=2.0, mis_bounds=(0.5, 2.5), chunk_size=4)
    weight_fn = build_is_weight_fn(is_mode=is_mode, tis_clip=2.0, mis_bounds=(0.5, 2.5))

    # 1. Single-token exact gradient parity vs dense true-q oracle.
    tok = torch.tensor([5], dtype=torch.int64)
    adv = torch.tensor([2.5], dtype=torch.float32)
    batch1 = _make_batch_for_sc(
        tok,
        q_logp_full[:, 5],
        adv,
        head_ids,
        head_vals,
        torch.ones((1,), dtype=torch.uint8),
    )
    z_sc = z_base.clone().requires_grad_(True)
    loss_fn.compute(z_sc, batch1).loss.backward()

    z_ref = z_base.clone().requires_grad_(True)
    p_logp = F.log_softmax(z_ref, dim=-1)
    with torch.no_grad():
        p_prob = p_logp.detach().exp()
        w_all = weight_fn(p_prob / q_logp_full.exp())
        w_tok = w_all[:, 5]
        c_coeff = q_logp_full.exp() * w_all
    loss_ref = -adv * (w_tok * p_logp[:, 5] - (c_coeff * p_logp).sum(dim=-1))
    loss_ref.sum().backward()
    assert z_sc.grad is not None and z_ref.grad is not None
    assert torch.allclose(z_sc.grad, z_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Constant non-zero advantage (bypassing GRPO): E_{t ~ q}[grad_z loss(t)] == 0.
    expected_grad = torch.zeros_like(z_base)
    for t_id in range(vocab):
        z_t = z_base.clone().requires_grad_(True)
        b_t = _make_batch_for_sc(
            torch.tensor([t_id], dtype=torch.int64),
            q_logp_full[:, t_id],
            adv,
            head_ids,
            head_vals,
            torch.ones((1,), dtype=torch.uint8),
        )
        loss_fn.compute(z_t, b_t).loss.backward()
        assert z_t.grad is not None
        expected_grad += float(q_full[t_id].item()) * z_t.grad
    assert expected_grad.abs().max().item() < 1e-5


def test_sequence_packer_shift_alignment_version_offsets_and_empty_preempted() -> None:
    # 1. Verify empty PREEMPTED leaves versions empty and min/max policy_version None.
    prompt = [10, 20, 30]
    tokens = list(prompt)
    mask = [0, 0, 0]
    slps: list[float] = []
    versions: list[TokenVersionSpan] = []
    extras: dict[str, list[np.ndarray]] = {}

    empty_br = BranchOutput(
        rollout_id="r-empty",
        output_token_ids=[],
        sampling_logprobs=[],
        token_versions=[],
        finish_reason=FinishReason.PREEMPTED,
    )
    min_v, max_v = merge_branch_segment(tokens, mask, slps, versions, extras, empty_br)
    assert min_v is None and max_v is None
    assert tokens == prompt and mask == [0, 0, 0] and not versions

    # 2. Merge two non-empty segments (v0 then v1) and verify global offset conversion.
    seg1 = BranchOutput(
        rollout_id="r-1",
        output_token_ids=[40, 41],
        sampling_logprobs=[-0.5, -0.7],
        token_versions=[TokenVersionSpan(start_offset=0, length=2, policy_version=0)],
        finish_reason=FinishReason.PREEMPTED,
        top_logprob_k=2,
        top_logprob_ids=np.array([[40, 41], [41, 40]], dtype="<i4").tobytes(),
        top_logprob_vals=np.array([[-0.5, -0.9], [-0.7, -0.8]], dtype="<f4").tobytes(),
        support_complete=np.array([0, 0], dtype=np.uint8).tobytes(),
    )
    seg2 = BranchOutput(
        rollout_id="r-1",
        output_token_ids=[42],
        sampling_logprobs=[-0.3],
        token_versions=[TokenVersionSpan(start_offset=0, length=1, policy_version=1)],
        finish_reason=FinishReason.STOP,
        top_logprob_k=2,
        top_logprob_ids=np.array([[42, 43]], dtype="<i4").tobytes(),
        top_logprob_vals=np.array([[-0.3, -1.2]], dtype="<f4").tobytes(),
        support_complete=np.array([0], dtype=np.uint8).tobytes(),
    )
    min_v, max_v = merge_branch_segment(tokens, mask, slps, versions, extras, seg1)
    assert (min_v, max_v) == (0, 0)
    min_v, max_v = merge_branch_segment(tokens, mask, slps, versions, extras, seg2)
    assert (min_v, max_v) == (0, 1)
    assert [(s.start_offset, s.length, s.policy_version) for s in versions] == [
        (3, 2, 0),
        (5, 1, 1),
    ]

    # 3. Store + SequencePacker Next-Token Shift alignment check.
    rec1 = RolloutRecord(
        rollout_id="r-1",
        group_id="g-1",
        problem_id="p-1",
        parent_rollout_id=None,
        token_ids=tokens,
        loss_mask=mask,
        sampling_logprobs=np.asarray(slps, dtype=np.float32),
        token_versions=versions,
        finish_reason="STOP",
        reward=1.0,
        rollout_start_ts=1.0,
        advantage=0.5,
        extras={k: np.concatenate(v, axis=0) for k, v in extras.items()},
        min_policy_version=min_v,
        max_policy_version=max_v,
    )
    rec2 = RolloutRecord(
        rollout_id="r-2",
        group_id="g-1",
        problem_id="p-1",
        parent_rollout_id=None,
        token_ids=[1, 2, 50, 51],
        loss_mask=[0, 0, 1, 1],
        sampling_logprobs=np.asarray([-0.2, -0.4], dtype=np.float32),
        token_versions=[TokenVersionSpan(start_offset=2, length=2, policy_version=1)],
        finish_reason="STOP",
        reward=0.0,
        rollout_start_ts=1.0,
        advantage=-0.5,
        extras={
            "top_logprob_ids": np.array([[50, 51], [51, 50]], dtype=np.int32),
            "top_logprob_vals": np.array([[-0.2, -1.5], [-0.4, -1.1]], dtype=np.float32),
            "support_complete": np.array([0, 0], dtype=np.uint8),
        },
        min_policy_version=1,
        max_policy_version=1,
    )

    store = InMemoryRolloutStore()
    ref1 = store.put(rec1)
    ref2 = store.put(rec2)
    assert len(store) == 2

    batch = SequencePacker.pack(store.get_batch([ref1, ref2]))
    # rec1 len=6 -> inp len=5 ([10,20,30,40,41]); rec2 len=4 -> inp len=3 ([1,2,50]).
    assert batch.cu_seqlens.tolist() == [0, 5, 8]
    assert batch.input_ids.tolist() == [10, 20, 30, 40, 41, 1, 2, 50]
    assert batch.position_ids.tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    # Active positions: in rec1 indices [2, 3, 4] predict [40, 41, 42]; in rec2 [6, 7] predict [50, 51].
    assert batch.active_indices.tolist() == [2, 3, 4, 6, 7]
    assert batch.active_target_ids.tolist() == [40, 41, 42, 50, 51]
    assert torch.allclose(
        batch.active_sampling_logprobs,
        torch.tensor([-0.5, -0.7, -0.3, -0.2, -0.4]),
    )
    assert batch.active_advantages.tolist() == [0.5, 0.5, 0.5, -0.5, -0.5]
    assert batch.active_extras["top_logprob_ids"][:, 0].tolist() == [40, 41, 42, 50, 51]
    assert (batch.min_policy_version, batch.max_policy_version) == (0, 1)

    store.release([ref1, ref2])
    assert len(store) == 0


def test_grpo_advantage_center_only_and_std_norm() -> None:
    def _rec(rid: str, reward: float) -> RolloutRecord:
        return RolloutRecord(
            rollout_id=rid,
            group_id="g",
            problem_id="p",
            parent_rollout_id=None,
            token_ids=[1, 2],
            loss_mask=[0, 1],
            sampling_logprobs=np.array([-0.1], dtype=np.float32),
            token_versions=[TokenVersionSpan(start_offset=1, length=1, policy_version=0)],
            finish_reason="STOP",
            reward=reward,
            rollout_start_ts=0.0,
        )

    recs = [_rec("a", 1.0), _rec("b", 1.0), _rec("c", 0.0), _rec("d", 0.0)]
    adv_center = GRPOAdvantage(normalize_std=False).compute(recs)
    assert adv_center == [0.5, 0.5, -0.5, -0.5]
    adv_norm = GRPOAdvantage(normalize_std=True).compute(recs)
    assert all(abs(abs(float(x)) - 1.0) < 1e-4 for x in adv_norm)


def test_standalone_qwen_export_reload_and_packed_causal_parity(tmp_path: Path) -> None:
    torch.manual_seed(5)
    cfg = QwenConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        qk_norm=True,
    )
    m1 = QwenForCausalLM(cfg)
    with torch.no_grad():
        for p in m1.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)

    adapter1 = QwenModelAdapter(m1)
    ckpt = adapter1.export_safetensors(tmp_path / "weights_v1.safetensors")
    assert ckpt.exists()

    m2 = QwenForCausalLM(cfg)
    m2.load_hf_weights(
        __import__("sparrl.models.layers", fromlist=["iter_safetensors_dir"]).iter_safetensors_dir(
            ckpt
        ),
        require_complete=True,
    )
    for (n1, p1), (n2, p2) in zip(
        m1.named_parameters(), m2.named_parameters(), strict=True
    ):
        assert n1 == n2 and torch.equal(p1, p2)

    # Verify packed forward matches independent single-sequence forward with zero cross-sequence bleed.
    s1 = torch.tensor([1, 5, 9, 12], dtype=torch.int64)
    s2 = torch.tensor([7, 3, 2], dtype=torch.int64)
    p1 = torch.arange(4, dtype=torch.int64)
    p2 = torch.arange(3, dtype=torch.int64)
    h1 = m1.forward_hidden(s1, p1, torch.tensor([0, 4], dtype=torch.int32))
    h2 = m1.forward_hidden(s2, p2, torch.tensor([0, 3], dtype=torch.int32))
    h_pack = m1.forward_hidden(
        torch.cat([s1, s2]),
        torch.cat([p1, p2]),
        torch.tensor([0, 4, 7], dtype=torch.int32),
    )
    assert torch.allclose(h_pack[:4], h1, atol=1e-6)
    assert torch.allclose(h_pack[4:], h2, atol=1e-6)


def test_core_decoupling_and_registries() -> None:
    """Enforce strict two-repo isolation and zero model/algo/env specialization in sparrl/core/."""
    sparrl_root = Path(__file__).resolve().parents[1] / "sparrl"
    for py_file in sparrl_root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import rollinfer" not in src and "from rollinfer" not in src, (
            f"Forbidden cross-repo import in {py_file}"
        )

    forbidden_core_terms = ("rollinfer", "score_centering", "dory", "qwen")
    for py_file in (sparrl_root / "core").rglob("*.py"):
        lowered = py_file.read_text(encoding="utf-8").lower()
        for term in forbidden_core_terms:
            assert term not in lowered, (
                f"Forbidden specialization term '{term}' found in core module {py_file.name}"
            )

    assert "score_centering_grpo" in ALGO_REGISTRY.names()
    assert "simple_verify" in ENV_REGISTRY.names()
    assert "qwen" in MODEL_REGISTRY.names()


@pytest.mark.asyncio
async def test_single_turn_worker_excludes_non_empty_preempted_before_grading_and_advantages() -> None:
    """Non-empty PREEMPTED partial branches must be dropped before grading and group advantages."""
    from sparrl.core.client import RolloutClient
    from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
    from sparrl.core.types import ProblemSpec
    from sparrl.plugins.algos.score_centering import build_score_centering_grpo
    from sparrl.plugins.envs.simple_verify import make_simple_verify_env
    from sparrl.protocol.tito import GenerateReq, GenerateResp, PauseMode, WeightSyncReport

    class _FakeClient(RolloutClient):
        def __init__(self, branches: list[BranchOutput]) -> None:
            self._branches = branches

        async def generate(self, req: GenerateReq) -> GenerateResp:
            return GenerateResp(req_id=req.req_id, group_id=req.group_id, branches=self._branches)

        async def sync_weights(
            self,
            target_version: int,
            source_uri: str,
            pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
            preempt_waiting: bool = True,
        ) -> WeightSyncReport:
            raise NotImplementedError

        async def health(self) -> dict:
            return {}

        async def close(self) -> None:
            return None

    def _mk_branch(rid: str, toks: list[int], reason: FinishReason) -> BranchOutput:
        r = len(toks)
        return BranchOutput(
            rollout_id=rid,
            output_token_ids=toks,
            sampling_logprobs=[-0.5] * r,
            token_versions=[TokenVersionSpan(start_offset=0, length=r, policy_version=0)],
            finish_reason=reason,
            top_logprob_k=2,
            top_logprob_ids=np.array([[tok, tok + 1] for tok in toks], dtype="<i4").tobytes(),
            top_logprob_vals=np.array([[-0.5, -1.0] for _ in toks], dtype="<f4").tobytes(),
            support_complete=np.zeros((r,), dtype=np.uint8).tobytes(),
        )

    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none", normalize_std=False)
    graded_ids: list[list[int]] = []

    def _rule(_prob: ProblemSpec, _text: str, resp_toks: list[int]) -> float:
        graded_ids.append(list(resp_toks))
        return 1.0 if resp_toks[0] == 99 else 0.0

    env = make_simple_verify_env(name="preempt_check", custom_rule=_rule)
    prob = ProblemSpec(problem_id="p-preempt", prompt_token_ids=[1, 2, 3])

    # Case 1: 1 LENGTH + 1 non-empty PREEMPTED with min_valid_group_size=2 -> dropped cleanly.
    store1 = InMemoryRolloutStore()
    worker1 = ProblemWorker(
        rollout_worker=RolloutWorker(_FakeClient([
            _mk_branch("b0", [5, 6], FinishReason.LENGTH),
            _mk_branch("b1", [99, 7], FinishReason.PREEMPTED),
        ]), algo, decode_fn=lambda ids: str(ids)),
        store=store1,
        env_plugin=env,
        algorithm=algo,
        config=RolloutConfig(group_size=2, min_valid_group_size=2, max_new_tokens=4),
    )
    res1 = await worker1.execute_problem(prob)
    assert res1 is None
    assert len(store1) == 0
    assert graded_ids == [[5, 6]]

    # Case 2: 2 LENGTH + 1 non-empty PREEMPTED -> only the 2 complete trajectories enter Store & advantages.
    graded_ids.clear()
    store2 = InMemoryRolloutStore()
    worker2 = ProblemWorker(
        rollout_worker=RolloutWorker(_FakeClient([
            _mk_branch("b0", [5, 6], FinishReason.LENGTH),
            _mk_branch("b1", [99, 7], FinishReason.PREEMPTED),
            _mk_branch("b2", [99, 8], FinishReason.STOP),
        ]), algo, decode_fn=lambda ids: str(ids)),
        store=store2,
        env_plugin=env,
        algorithm=algo,
        config=RolloutConfig(group_size=3, min_valid_group_size=2, max_new_tokens=4),
    )
    res2 = await worker2.execute_problem(prob)
    assert res2 is not None
    assert res2.rollout_refs == ["b0", "b2"]
    assert res2.rewards == [0.0, 1.0]
    assert res2.advantages == [-0.5, 0.5]
    assert len(store2) == 2
    assert sorted(graded_ids) == [[5, 6], [99, 8]]
