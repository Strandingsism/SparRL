"""M2-2 Layer 2 tests: DiskRolloutStore, RuntimeConfigWatcher, and clean-restart recovery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import subprocess
import time
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
import torch

from sparrl.core.client import HttpRolloutClient, RolloutClient
from sparrl.core.controller import AsyncController, CurriculumSampler, SyncController
from sparrl.core.learner import Learner, LearnerConfig, SafetensorsWeightPublisher
from sparrl.core.ops import (
    RecoveryCheckpointManager,
    RuntimeConfig,
    RuntimeConfigWatcher,
)
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import DiskRolloutStore
from sparrl.core.types import ProblemSpec, RolloutRecord
from sparrl.models.qwen import QwenConfig, QwenForCausalLM, QwenModelAdapter
from sparrl.plugins.algos.score_centering import build_score_centering_grpo
from sparrl.plugins.base import EnvPlugin, PerRolloutGrader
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

MODEL_DIR = Path("/home/kevin/ai-infra/models/Qwen3-0.6B")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")


class _SimpleGrader(PerRolloutGrader):
    def __init__(self, fn) -> None:
        self._fn = fn

    def grade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        return float(self._fn(problem, response_text, response_token_ids))


def _mk_branch(
    rid: str, toks: list[int], policy_version: int, top_k: int = 2
) -> BranchOutput:
    r = len(toks)
    ids = np.array([[tok, (tok + 1) % 32] for tok in toks], dtype="<i4").tobytes()
    vals = np.array([[-0.5, -1.1] for _ in toks], dtype="<f4").tobytes()
    sup = np.zeros((r,), dtype=np.uint8).tobytes()
    return BranchOutput(
        rollout_id=rid,
        output_token_ids=list(toks),
        sampling_logprobs=[-0.5] * r,
        token_versions=[TokenVersionSpan(start_offset=0, length=r, policy_version=policy_version)],
        finish_reason=FinishReason.STOP,
        top_logprob_k=top_k,
        top_logprob_ids=ids,
        top_logprob_vals=vals,
        support_complete=sup,
    )


class _StatefulFakeGatewayClient(RolloutClient):
    """In-memory mock gateway tracking active policy version, lock, and staged version."""

    def __init__(
        self,
        *,
        initial_version: int = 0,
        dispatch_locked: bool = False,
        staged_policy_version: int | None = None,
        on_sync=None,
    ) -> None:
        self.version = initial_version
        self.dispatch_locked = dispatch_locked
        self.staged_policy_version = staged_policy_version
        self.synced_versions: list[int] = []
        self.synced_uris: list[str] = []
        self._on_sync = on_sync

    async def generate(self, req: GenerateReq) -> GenerateResp:
        await asyncio.sleep(0.01)
        branches = [
            _mk_branch(rid, [4 + i, 8 + i], policy_version=self.version)
            for i, rid in enumerate(req.rollout_ids)
        ]
        return GenerateResp(req_id=req.req_id, group_id=req.group_id, branches=branches)

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> WeightSyncReport:
        if target_version <= self.version:
            return WeightSyncReport(
                ok=False,
                target_version=target_version,
                global_version=self.version,
                dispatch_locked=self.dispatch_locked,
                resumed_replicas=[],
                failed_replicas={},
                drained_preempted_ids=[],
                undrained_preempted_ids=[],
                error_msg="non-monotonic version",
            )
        self.version = target_version
        self.dispatch_locked = False
        self.staged_policy_version = None
        self.synced_versions.append(target_version)
        self.synced_uris.append(source_uri)
        if self._on_sync is not None:
            self._on_sync(target_version)
        return WeightSyncReport(
            ok=True,
            target_version=target_version,
            global_version=self.version,
            dispatch_locked=False,
            resumed_replicas=["r0"],
            failed_replicas={},
            drained_preempted_ids=[],
            undrained_preempted_ids=[],
        )

    async def health(self) -> dict[str, Any]:
        return {
            "global_policy_version": self.version,
            "staged_policy_version": self.staged_policy_version,
            "dispatch_locked": self.dispatch_locked,
        }

    async def close(self) -> None:
        return None


def _tiny_qwen_adapter(seed: int = 7) -> QwenModelAdapter:
    torch.manual_seed(seed)
    cfg = QwenConfig(
        vocab_size=32,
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
                p.normal_(0.0, 0.05)
    return QwenModelAdapter(model)


def test_disk_rollout_store_roundtrip_orphan_cleanup_release_and_clear(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "disk_store"
    store = DiskRolloutStore(store_dir)
    assert len(store) == 0

    online_rec = RolloutRecord(
        rollout_id="rec-online-1",
        group_id="g1",
        problem_id="p1",
        parent_rollout_id=None,
        token_ids=[1, 2, 10, 11, 90, 20],
        loss_mask=[0, 0, 1, 1, 0, 1],
        sampling_logprobs=np.array([-0.5, -0.7, -0.3], dtype=np.float32),
        token_versions=[
            TokenVersionSpan(start_offset=2, length=2, policy_version=0),
            TokenVersionSpan(start_offset=5, length=1, policy_version=1),
        ],
        finish_reason="STOP",
        reward=1.0,
        rollout_start_ts=123.5,
        advantage=np.array([0.5, 0.25, -0.1], dtype=np.float32),
        extras={
            "top_logprob_ids": np.array([[10, 11], [11, 10], [20, 21]], dtype=np.int32),
            "top_logprob_vals": np.array([[-0.5, -1.0], [-0.7, -0.9], [-0.3, -1.2]], dtype=np.float32),
            "support_complete": np.array([0, 0, 1], dtype=np.uint8),
        },
        min_policy_version=0,
        max_policy_version=1,
        turn_boundaries=[5, 6],
    )
    offline_rec = RolloutRecord(
        rollout_id="rec-offline-2",
        group_id="g2",
        problem_id="p2",
        parent_rollout_id=None,
        token_ids=[1, 2, 3, 4],
        loss_mask=[0, 0, 1, 1],
        sampling_logprobs=None,
        token_versions=[],
        finish_reason="STOP",
        reward=0.0,
        rollout_start_ts=124.0,
        advantage=1.0,
        extras={},
        min_policy_version=None,
        max_policy_version=None,
        turn_boundaries=[4],
    )

    ref1 = store.put(online_rec)
    ref2 = store.put(offline_rec)
    assert len(store) == 2

    # Inject crash debris: .tmp files, orphan .npz, corrupt .meta.json + .npz, dangling .meta.json.
    (store_dir / "crashed.npz.tmp").write_bytes(b"partial")
    (store_dir / "crashed.meta.json.tmp").write_text("{", encoding="utf-8")
    (store_dir / "orphan_only.npz").write_bytes(b"orphan")
    (store_dir / "broken_json.meta.json").write_text("{bad json", encoding="utf-8")
    (store_dir / "broken_json.npz").write_bytes(b"paired-with-broken")
    (store_dir / "dangling_marker.meta.json").write_text(
        json.dumps(
            {
                "rollout_id": "dangling_marker",
                "group_id": "g",
                "problem_id": "p",
                "parent_rollout_id": None,
                "finish_reason": "STOP",
                "reward": 0.0,
                "rollout_start_ts": 0.0,
                "has_sampling_logprobs": False,
                "advantage_kind": "none",
                "advantage_scalar": None,
                "extra_keys": [],
                "token_versions": [],
                "min_policy_version": None,
                "max_policy_version": None,
                "turn_boundaries": [],
            }
        ),
        encoding="utf-8",
    )

    reopened = DiskRolloutStore(store_dir)
    assert reopened.last_cleanup_stats == {"tmp": 2, "broken_meta": 2, "orphan_npz": 2}
    assert len(reopened) == 2

    got1, got2 = reopened.get_batch([ref1, ref2])
    assert got1.token_ids == online_rec.token_ids
    assert got1.loss_mask == online_rec.loss_mask
    assert got1.sampling_logprobs is not None
    assert np.allclose(got1.sampling_logprobs, online_rec.sampling_logprobs)
    assert isinstance(got1.advantage, np.ndarray)
    assert np.allclose(got1.advantage, online_rec.advantage)
    assert got1.turn_boundaries == [5, 6]
    assert (got1.min_policy_version, got1.max_policy_version) == (0, 1)
    assert np.array_equal(got1.extras["top_logprob_ids"], online_rec.extras["top_logprob_ids"])

    assert got2.sampling_logprobs is None
    assert got2.advantage == 1.0
    assert got2.token_versions == []

    # Release revokes .meta.json and deletes .npz with zero residue for ref1.
    reopened.release([ref1])
    assert len(reopened) == 1
    assert not (store_dir / f"{ref1}.meta.json").exists()
    assert not (store_dir / f"{ref1}.npz").exists()

    # Clear removes remaining committed records leaving store directory completely empty.
    cleared = reopened.clear()
    assert cleared == 1
    assert len(reopened) == 0
    assert list(store_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_runtime_config_watcher_validation_and_post_sync_reload_no_livelock(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "runtime_config.json"
    init_cfg = RuntimeConfig(
        max_inflight_problems=2,
        ready_queue_watermark=3,
        groups_per_step=1,
        group_size=2,
        min_valid_group_size=2,
        max_staleness=4,
        weight_sync_interval=2,
    )
    cfg_path.write_text(json.dumps({"max_staleness": 4, "weight_sync_interval": 2}), encoding="utf-8")
    watcher = RuntimeConfigWatcher(cfg_path, init_cfg)
    assert watcher.maybe_reload() is None

    # Invalid JSON, unknown key, and livelock config must all be rejected cleanly.
    cfg_path.write_text("{not-json", encoding="utf-8")
    assert watcher.maybe_reload() is None and watcher.last_error is not None
    assert watcher.current == init_cfg

    cfg_path.write_text(json.dumps({"nonexistent_key": 1}), encoding="utf-8")
    assert watcher.maybe_reload() is None and watcher.last_error is not None
    assert watcher.current == init_cfg

    cfg_path.write_text(json.dumps({"max_staleness": 0, "weight_sync_interval": 2}), encoding="utf-8")
    assert watcher.maybe_reload() is None and watcher.last_error is not None
    assert watcher.current == init_cfg

    for bad_payload in (
        {"group_size": 2.5},
        {"group_size": True},
        {"max_staleness": 1.5},
    ):
        cfg_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert watcher.maybe_reload() is None and watcher.last_error is not None
        assert watcher.current == init_cfg

    # Live AsyncController: tighten to max_staleness=0, weight_sync_interval=1 mid-interval.
    # Because hot-reload activates ONLY after a successful weight sync (step 2 -> v2),
    # step 3 immediately runs on v2 -> v3 with zero livelock and syncs on every step thereafter!
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env = EnvPlugin(
        name="hot_env",
        per_rollout_grader=_SimpleGrader(lambda _p, _t, toks: 1.0 if toks[0] == 4 else 0.0),
    )
    store = DiskRolloutStore(tmp_path / "store")
    observed_configs_on_sync: list[tuple[int, int | None, int]] = []

    client = _StatefulFakeGatewayClient(initial_version=0)
    learner = Learner(
        _tiny_qwen_adapter(seed=3),
        algo,
        store,
        device="cpu",
        config=LearnerConfig(learning_rate=1e-2, optimizer_type="sgd"),
    )
    pw = ProblemWorker(
        RolloutWorker(client, algo, str),
        store,
        env,
        algo,
        RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    publisher = SafetensorsWeightPublisher(tmp_path / "exports")

    # Pre-write the tightened config BEFORE step 1 finishes; it must NOT activate before v2 sync!
    cfg_path.write_text(json.dumps({"max_staleness": 0, "weight_sync_interval": 1}), encoding="utf-8")
    controller = AsyncController(
        curriculum=CurriculumSampler([ProblemSpec(problem_id="p0", prompt_token_ids=[1, 2, 3])]),
        problem_worker=pw,
        learner=learner,
        client=client,
        publisher=publisher,
        runtime_config=init_cfg,
        config_watcher=watcher,
    )
    try:
        steps = await controller.run(num_steps=3)
    finally:
        controller.close()

    # Step 1 (v0->v1): no sync (interval=2).
    # Step 2 (v1->v2): sync v2, THEN hot-reload switches to max_staleness=0, weight_sync_interval=1.
    # Step 3 (v2->v3): runs without livelock and immediately syncs v3 (new interval=1)!
    assert [s.sync_report.global_version if s.sync_report else None for s in steps] == [
        None,
        2,
        3,
    ]
    assert controller.runtime_config.max_staleness == 0
    assert controller.runtime_config.weight_sync_interval == 1
    assert len(store) == 0


@pytest.mark.asyncio
async def test_clean_restart_checkpoint_recovery_state_parity_and_dirty_gateway_rejection(
    tmp_path: Path,
) -> None:
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    env = EnvPlugin(
        name="ckpt_env",
        per_rollout_grader=_SimpleGrader(lambda _p, _t, toks: 1.0 if toks[0] == 4 else 0.0),
    )
    store1 = DiskRolloutStore(tmp_path / "store")
    client1 = _StatefulFakeGatewayClient(initial_version=0)
    adapter1 = _tiny_qwen_adapter(seed=19)
    learner1 = Learner(
        adapter1,
        algo,
        store1,
        device="cpu",
        config=LearnerConfig(learning_rate=1e-2, optimizer_type="adamw", weight_decay=0.01),
    )
    problems = [
        ProblemSpec(problem_id="p0", prompt_token_ids=[1, 2, 3]),
        ProblemSpec(problem_id="p1", prompt_token_ids=[2, 3, 4]),
    ]
    curriculum1 = CurriculumSampler(problems)
    pw1 = ProblemWorker(
        RolloutWorker(client1, algo, str),
        store1,
        env,
        algo,
        RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    publisher1 = SafetensorsWeightPublisher(tmp_path / "exports1")
    ctrl1 = SyncController(curriculum1, pw1, learner1, client1, publisher1)

    # Step 1 (v0 -> v1) with AdamW momentum/variance state populated.
    step1 = await ctrl1.run_step(sync_weights=True)
    assert step1.metrics.policy_version_after == 1
    assert curriculum1.cursor == 1

    ckpt_mgr = RecoveryCheckpointManager(tmp_path / "checkpoints")
    ckpt_dir = ckpt_mgr.save(
        learner1, curriculum=curriculum1, completed_problem_ids=["p0"]
    )
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "optimizer.pt").is_file()
    assert (ckpt_dir / "controller_state.json").is_file()

    # Leave an abandoned committed record in disk store simulating unconsumed queue on crash.
    store1.put(
        RolloutRecord(
            rollout_id="abandoned-r0",
            group_id="g-old",
            problem_id="p-old",
            parent_rollout_id=None,
            token_ids=[1, 2, 3],
            loss_mask=[0, 0, 1],
            sampling_logprobs=np.array([-0.4], dtype=np.float32),
            token_versions=[TokenVersionSpan(start_offset=2, length=1, policy_version=1)],
            finish_reason="STOP",
            reward=0.0,
            rollout_start_ts=0.0,
        )
    )
    assert len(store1) == 1

    # Dirty gateway (not restarted to v0) must be rejected BEFORE mutating learner or clearing store!
    adapter_bad = _tiny_qwen_adapter(seed=99)
    learner_bad = Learner(
        adapter_bad,
        algo,
        store1,
        device="cpu",
        config=LearnerConfig(learning_rate=1e-2, optimizer_type="adamw", weight_decay=0.01),
    )
    for dirty_client in (
        _StatefulFakeGatewayClient(initial_version=2),
        _StatefulFakeGatewayClient(initial_version=0, dispatch_locked=True),
        _StatefulFakeGatewayClient(initial_version=0, staged_policy_version=1),
    ):
        with pytest.raises(RuntimeError, match="Clean-restart recovery requires a fresh"):
            await ckpt_mgr.restore(learner_bad, store1, client=dirty_client)
    assert learner_bad.global_step == 0
    assert len(store1) == 1  # Store untouched on fail-fast!

    # Clean restart: fresh adapter, fresh AdamW Learner, fresh Curriculum, fresh DiskStore, fresh v0 gateway.
    store2 = DiskRolloutStore(tmp_path / "store")
    adapter2 = _tiny_qwen_adapter(seed=777)  # Deliberately different random init
    learner2 = Learner(
        adapter2,
        algo,
        store2,
        device="cpu",
        config=LearnerConfig(learning_rate=1e-2, optimizer_type="adamw", weight_decay=0.01),
    )
    curriculum2 = CurriculumSampler(problems)
    client2 = _StatefulFakeGatewayClient(initial_version=0)

    restored = await ckpt_mgr.restore(
        learner2, store2, client=client2, curriculum=curriculum2
    )
    assert restored.global_step == 1
    assert restored.policy_version == 1
    assert restored.problem_cursor == 1
    assert restored.completed_problem_ids == ["p0"]
    assert restored.cleared_store_records == 1
    assert restored.sync_report is not None and restored.sync_report.global_version == 1
    assert client2.version == 1
    assert len(store2) == 0
    assert curriculum2.cursor == 1

    # Verify bitwise weight equality + Step 2 exact numerical parity vs uninterrupted learner1.
    for p1, p2 in zip(adapter1.parameters(), adapter2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    # Clear abandoned record in store1 too, then run identical Step 2 on both learners.
    store1.clear()
    pw2 = ProblemWorker(
        RolloutWorker(client2, algo, str),
        store2,
        env,
        algo,
        RolloutConfig(group_size=2, min_valid_group_size=2),
    )
    ctrl2 = SyncController(
        curriculum2, pw2, learner2, client2, SafetensorsWeightPublisher(tmp_path / "exports2")
    )
    res_orig = await ctrl1.run_step(sync_weights=True)
    res_restored = await ctrl2.run_step(sync_weights=True)

    assert abs(res_orig.metrics.loss - res_restored.metrics.loss) < 1e-6
    assert abs(res_orig.metrics.param_delta_norm - res_restored.metrics.param_delta_norm) < 1e-6
    for p1, p2 in zip(adapter1.parameters(), adapter2.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


@pytest.mark.asyncio
async def test_relative_checkpoint_and_export_paths_resolve_to_absolute_source_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative export_dir / checkpoint_dir must transmit absolute file paths to inference gateway."""
    monkeypatch.chdir(tmp_path)
    algo = build_score_centering_grpo(top_k_logprobs=2, is_mode="none")
    store = DiskRolloutStore("rel_store")
    adapter = _tiny_qwen_adapter(seed=31)
    learner = Learner(adapter, algo, store, device="cpu")
    learner.global_step = 1
    learner.policy_version = 1

    client_pub = _StatefulFakeGatewayClient(initial_version=0)
    pub = SafetensorsWeightPublisher("rel_exports")
    exported, _ = await pub.publish(adapter, client_pub, target_version=1)
    assert exported.is_absolute()
    assert len(client_pub.synced_uris) == 1
    assert Path(client_pub.synced_uris[0]).is_absolute()

    ckpt_mgr = RecoveryCheckpointManager("rel_ckpts")
    ckpt_mgr.save(learner)
    client_rec = _StatefulFakeGatewayClient(initial_version=0)
    await ckpt_mgr.restore(learner, store, client=client_rec)
    assert len(client_rec.synced_uris) == 1
    assert Path(client_rec.synced_uris[0]).is_absolute()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_rollinfer_server(port: int, ipc_dir: Path) -> subprocess.Popen:
    cmd = [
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
        "64",
        "--max-decode-batch-size",
        "16",
        "--ops-backend",
        "triton",
        "--attention-backend",
        "triton",
        "--disable-cuda-graph",
        "--ipc-dir",
        str(ipc_dir),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


async def _wait_for_v0_server(
    client: HttpRolloutClient, proc: subprocess.Popen, timeout_sec: float = 90.0
) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise RuntimeError(
                f"Inference server exited early (rc={proc.returncode}):\n{out}\n{err}"
            )
        try:
            health = await client.health()
            if (
                health.get("global_policy_version") == 0
                and not health.get("dispatch_locked", True)
            ):
                return
        except Exception as exc:
            last_err = exc
        await asyncio.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for inference server: {last_err}")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


@pytest.mark.asyncio
async def test_m2_2_qwen3_06b_dual_restart_checkpoint_recovery_e2e(
    tmp_path: Path,
) -> None:
    """Real 12GB dual-restart recovery: Step 1 (v1) -> save checkpoint -> kill RollInfer & Learner
    -> restart fresh RollInfer (v0) & Learner -> restore() aligns to v1 -> Step 2 (v2) passes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Qwen3-0.6B dual-restart E2E test")
    if not MODEL_DIR.exists():
        pytest.skip(f"Local Qwen3-0.6B weights not found at {MODEL_DIR}")
    if not ROLLINFER_PYTHON.exists():
        pytest.skip(f"Inference server Python not found at {ROLLINFER_PYTHON}")

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt_text = (
        "<|im_start|>user\nReturn a single integer between 1 and 5.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    prompt_ids = tokenizer.encode(prompt_text).ids
    problems = [
        ProblemSpec(problem_id="rec-p0", prompt_token_ids=prompt_ids, prompt_text=prompt_text),
        ProblemSpec(problem_id="rec-p1", prompt_token_ids=prompt_ids, prompt_text=prompt_text),
    ]
    algorithm = build_score_centering_grpo(top_k_logprobs=128, is_mode="none", chunk_size=128)
    store_dir = tmp_path / "disk_store"
    ckpt_mgr = RecoveryCheckpointManager(tmp_path / "checkpoints")

    import itertools

    idx_counter = itertools.count()

    def _mixed_rule(_prob: ProblemSpec, _text: str, _toks: list[int]) -> float:
        return 1.0 if (next(idx_counter) % 2 == 0) else 0.0

    env_plugin = make_simple_verify_env(name="m2_2_rec_verify", custom_rule=_mixed_rule)
    rollout_cfg = RolloutConfig(
        group_size=4,
        min_valid_group_size=4,
        max_new_tokens=20,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        seeds=(501, 502, 503, 504),
        deterministic=True,
    )

    proc1: subprocess.Popen | None = None
    proc2: subprocess.Popen | None = None
    client1: HttpRolloutClient | None = None
    client2: HttpRolloutClient | None = None

    try:
        # --- Run 1: Execute Step 1 (v0 -> v1), save checkpoint, leave abandoned disk record ---
        port1 = _find_free_port()
        proc1 = _launch_rollinfer_server(port1, tmp_path / "ipc1")
        client1 = HttpRolloutClient(f"http://127.0.0.1:{port1}", timeout_sec=120.0)
        await _wait_for_v0_server(client1, proc1)

        store1 = DiskRolloutStore(store_dir)
        adapter1 = QwenModelAdapter.from_pretrained(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
        learner1 = Learner(
            adapter1,
            algorithm,
            store1,
            device="cuda",
            config=LearnerConfig(learning_rate=3e-2, optimizer_type="sgd", logprob_diag_chunk_size=128),
        )
        curr1 = CurriculumSampler(problems)
        pw1 = ProblemWorker(
            RolloutWorker(client1, algorithm, lambda ids: tokenizer.decode(ids, skip_special_tokens=False)),
            store1,
            env_plugin,
            algorithm,
            rollout_cfg,
        )
        ctrl1 = SyncController(curr1, pw1, learner1, client1, SafetensorsWeightPublisher(tmp_path / "exp1"))
        step1 = await ctrl1.run_step(sync_weights=True)
        assert step1.metrics.policy_version_after == 1
        assert step1.metrics.param_delta_norm > 0.0

        ckpt_mgr.save(learner1, curriculum=curr1, completed_problem_ids=["rec-p0"])
        # Simulate crash residue left in DiskRolloutStore from Run 1.
        store1.put(
            RolloutRecord(
                rollout_id="run1-unconsumed",
                group_id="g-run1",
                problem_id="rec-p1",
                parent_rollout_id=None,
                token_ids=[1, 2, 3],
                loss_mask=[0, 0, 1],
                sampling_logprobs=np.array([-0.5], dtype=np.float32),
                token_versions=[TokenVersionSpan(start_offset=2, length=1, policy_version=1)],
                finish_reason="STOP",
                reward=0.0,
                rollout_start_ts=0.0,
            )
        )
        assert len(store1) == 1

        # Destroy Run 1 completely (both RollInfer server and SparRL Learner/model).
        await client1.close()
        client1 = None
        _stop_proc(proc1)
        proc1 = None
        del ctrl1, pw1, learner1, adapter1, store1
        torch.cuda.empty_cache()

        # --- Run 2: Clean restart of BOTH RollInfer (fresh v0) and SparRL Learner ---
        port2 = _find_free_port()
        proc2 = _launch_rollinfer_server(port2, tmp_path / "ipc2")
        client2 = HttpRolloutClient(f"http://127.0.0.1:{port2}", timeout_sec=120.0)
        await _wait_for_v0_server(client2, proc2)

        store2 = DiskRolloutStore(store_dir)
        assert len(store2) == 1  # Still sees committed unconsumed record before restore()
        adapter2 = QwenModelAdapter.from_pretrained(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
        learner2 = Learner(
            adapter2,
            algorithm,
            store2,
            device="cuda",
            config=LearnerConfig(learning_rate=3e-2, optimizer_type="sgd", logprob_diag_chunk_size=128),
        )
        curr2 = CurriculumSampler(problems)

        restored = await ckpt_mgr.restore(learner2, store2, client=client2, curriculum=curr2)
        assert restored.global_step == 1
        assert restored.policy_version == 1
        assert restored.problem_cursor == 1
        assert restored.completed_problem_ids == ["rec-p0"]
        assert restored.cleared_store_records == 1
        assert len(store2) == 0
        assert restored.sync_report is not None and restored.sync_report.global_version == 1

        health_aligned = await client2.health()
        assert health_aligned["global_policy_version"] == 1

        # Execute Step 2 (v1 -> v2) after dual restart and verify zero-staleness weight parity at v1!
        pw2 = ProblemWorker(
            RolloutWorker(client2, algorithm, lambda ids: tokenizer.decode(ids, skip_special_tokens=False)),
            store2,
            env_plugin,
            algorithm,
            rollout_cfg,
        )
        ctrl2 = SyncController(curr2, pw2, learner2, client2, SafetensorsWeightPublisher(tmp_path / "exp2"))
        step2 = await ctrl2.run_step(sync_weights=True)
        m2 = step2.metrics
        assert m2.step == 2
        assert m2.policy_version_before == 1 and m2.policy_version_after == 2
        assert step2.sync_report is not None and step2.sync_report.global_version == 2
        assert m2.zero_staleness_logprob_abs_diff_mean is not None
        assert m2.zero_staleness_logprob_abs_diff_mean < 0.15
        assert m2.param_delta_norm > 0.0
        assert len(store2) == 0

        print(
            f"\n[M2-2 Layer 2 Dual-Restart E2E] restored_v={restored.policy_version}, "
            f"step2_zero_staleness_diff_mean={m2.zero_staleness_logprob_abs_diff_mean:.4f}, "
            f"step2_param_delta={m2.param_delta_norm:.4f}"
        )
    finally:
        if client1 is not None:
            await client1.close()
        if client2 is not None:
            await client2.close()
        _stop_proc(proc1)
        _stop_proc(proc2)
