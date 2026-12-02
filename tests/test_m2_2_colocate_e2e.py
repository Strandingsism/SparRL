"""M2-2 Layer 4 tests: SparRL two-stage publisher confirmation and 12GB colocate SLEEP/WAKE E2E."""

from __future__ import annotations

import asyncio
import itertools
from pathlib import Path
import socket
import subprocess
import time
from typing import Any

import pytest
from tokenizers import Tokenizer
import torch

from sparrl.core.client import HttpRolloutClient, RolloutClient
from sparrl.core.learner import Learner, LearnerConfig, SafetensorsWeightPublisher
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import InMemoryRolloutStore
from sparrl.core.types import ProblemSpec
from sparrl.models.qwen import QwenModelAdapter
from sparrl.plugins.algos.score_centering import build_score_centering_grpo
from sparrl.plugins.base import ModelAdapter
from sparrl.plugins.envs.simple_verify import make_simple_verify_env
from sparrl.protocol.tito import (
    GenerateReq,
    GenerateResp,
    PauseMode,
    SleepWakeReport,
    WeightSyncReport,
)

MODEL_DIR = Path("/home/kevin/ai-infra/models/Qwen3-0.6B")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")


@pytest.mark.asyncio
async def test_publisher_two_stage_confirmation_unit(tmp_path: Path) -> None:
    """SafetensorsWeightPublisher must validate staged_policy_version when resume=False
    and global_version + unlocked dispatch when resume=True."""

    class _StubModel(ModelAdapter):
        def forward_hidden(self, input_ids, position_ids, cu_seqlens):
            raise NotImplementedError

        def compute_logits(self, hidden_states):
            raise NotImplementedError

        def export_safetensors(self, output_path: Path) -> Path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"stub")
            return output_path

        def parameters(self):
            return ()

        def train(self, mode: bool = True):
            return self

    class _TwoStageFakeClient(RolloutClient):
        def __init__(self) -> None:
            self.global_version = 0
            self.staged_version: int | None = None
            self.locked = False

        async def generate(self, req: GenerateReq) -> GenerateResp:
            raise NotImplementedError

        async def sync_weights(
            self,
            target_version: int,
            source_uri: str,
            pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
            preempt_waiting: bool = True,
            resume: bool = True,
        ) -> WeightSyncReport:
            if not resume:
                self.staged_version = target_version
                self.locked = True
                return WeightSyncReport(
                    ok=True,
                    target_version=target_version,
                    global_version=self.global_version,
                    staged_policy_version=self.staged_version,
                    dispatch_locked=True,
                    resumed_replicas=[],
                    failed_replicas={},
                    drained_preempted_ids=[],
                    undrained_preempted_ids=[],
                )
            self.global_version = target_version
            self.staged_version = None
            self.locked = False
            return WeightSyncReport(
                ok=True,
                target_version=target_version,
                global_version=self.global_version,
                staged_policy_version=None,
                dispatch_locked=False,
                resumed_replicas=["r0"],
                failed_replicas={},
                drained_preempted_ids=[],
                undrained_preempted_ids=[],
            )

        async def wake(self, tags: list[str], resume: bool = True) -> SleepWakeReport:
            if resume and self.staged_version is not None:
                self.global_version = self.staged_version
                self.staged_version = None
                self.locked = False
            return SleepWakeReport(
                ok=True,
                tags=list(tags),
                global_version=self.global_version,
                staged_policy_version=self.staged_version,
                dispatch_locked=self.locked,
                failed_replicas={},
            )

        async def health(self) -> dict[str, Any]:
            return {
                "global_policy_version": self.global_version,
                "staged_policy_version": self.staged_version,
                "dispatch_locked": self.locked,
            }

        async def close(self) -> None:
            return None

    pub = SafetensorsWeightPublisher(tmp_path / "exports")
    client = _TwoStageFakeClient()
    model = _StubModel()

    # Stage 1: publish(resume=False) confirms staged_policy_version=1, global_version=0, locked=True.
    _, rep_staged = await pub.publish(model, client, target_version=1, resume=False)
    assert rep_staged.ok
    assert rep_staged.global_version == 0
    assert rep_staged.staged_policy_version == 1
    assert rep_staged.dispatch_locked

    # Stage 2: wake(["kv_cache"], resume=True) publishes v1 and unlocks dispatch.
    wake_rep = await client.wake(["kv_cache"], resume=True)
    assert wake_rep.ok
    assert wake_rep.global_version == 1
    assert wake_rep.staged_policy_version is None
    assert not wake_rep.dispatch_locked

    # Standard publish(resume=True) confirms global_version=2, staged=None, unlocked.
    _, rep_pub = await pub.publish(model, client, target_version=2, resume=True)
    assert rep_pub.ok and rep_pub.global_version == 2 and rep_pub.staged_policy_version is None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _query_gpu_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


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


@pytest.mark.asyncio
async def test_m2_2_qwen3_06b_single_gpu_colocate_sleep_wake_e2e(tmp_path: Path) -> None:
    """Real 12GB RTX colocate lifecycle:
    v0 rollout -> SLEEP([kv_cache, weights]) (measure real GPU VRAM release) ->
    Learner train_step (v0->v1) -> WAKE([weights], resume=False) ->
    publish(v1, resume=False) -> WAKE([kv_cache], resume=True) -> v1 rollout + logprob parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for colocate SLEEP/WAKE E2E test")
    if not MODEL_DIR.exists():
        pytest.skip(f"Local Qwen3-0.6B weights not found at {MODEL_DIR}")
    if not ROLLINFER_PYTHON.exists():
        pytest.skip(f"Inference server Python not found at {ROLLINFER_PYTHON}")

    port = _find_free_port()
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
        "128",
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
    client = HttpRolloutClient(f"http://127.0.0.1:{port}", timeout_sec=120.0)

    try:
        await _wait_for_v0_server(client, proc)
        tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        prompt_text = (
            "<|im_start|>user\nPick an integer between 1 and 5.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        prompt_ids = tokenizer.encode(prompt_text).ids
        problem = ProblemSpec(
            problem_id="colocate-p0",
            prompt_token_ids=prompt_ids,
            prompt_text=prompt_text,
        )

        algorithm = build_score_centering_grpo(
            top_k_logprobs=128, is_mode="none", chunk_size=128
        )
        counter = itertools.count()
        env_plugin = make_simple_verify_env(
            name="colocate_verify",
            custom_rule=lambda _p, _t, _toks: 1.0 if (next(counter) % 2 == 0) else 0.0,
        )
        store = InMemoryRolloutStore()
        rollout_cfg = RolloutConfig(
            group_size=4,
            min_valid_group_size=4,
            max_new_tokens=20,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seeds=(601, 602, 603, 604),
            deterministic=True,
        )
        pworker = ProblemWorker(
            RolloutWorker(
                client, algorithm, lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
            ),
            store,
            env_plugin,
            algorithm,
            rollout_cfg,
        )

        # 1. Collect v0 rollout while RollInfer is awake (before instantiating Learner on GPU).
        group_v0 = await pworker.execute_problem(problem, group_id="colocate-g0")
        assert group_v0 is not None and len(group_v0.rollout_refs) == 4
        vram_before_sleep_mib = _query_gpu_used_mib()

        # 2. SLEEP(["kv_cache", "weights"]) and verify real GPU VRAM release.
        sleep_rep = await client.sleep(["kv_cache", "weights"])
        assert sleep_rep.ok
        assert sleep_rep.dispatch_locked
        assert sleep_rep.global_version == 0
        assert sleep_rep.staged_policy_version is None
        health_sleeping = await client.health()
        assert health_sleeping["replicas"]["replica-0"]["state"] == "SLEEPING"

        # Brief settle for allocator cache release before reading nvidia-smi.
        await asyncio.sleep(0.3)
        vram_after_sleep_mib = _query_gpu_used_mib()
        vram_released_mib = vram_before_sleep_mib - vram_after_sleep_mib
        assert vram_released_mib >= 900, (
            f"Expected >= 900 MiB released by SLEEP([kv_cache, weights]) on Qwen3-0.6B, "
            f"got before={vram_before_sleep_mib} MiB, after={vram_after_sleep_mib} MiB "
            f"(released={vram_released_mib} MiB)"
        )

        # 3. Train Learner step (v0 -> v1) while RollInfer is asleep.
        adapter = QwenModelAdapter.from_pretrained(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
        learner = Learner(
            adapter,
            algorithm,
            store,
            device="cuda",
            config=LearnerConfig(learning_rate=3e-2, optimizer_type="sgd", logprob_diag_chunk_size=128),
        )
        metrics_v1 = learner.train_step(group_v0.rollout_refs)
        assert metrics_v1.policy_version_after == 1
        assert metrics_v1.param_delta_norm > 0.0
        assert len(store) == 0

        # 4. Two-stage wake & staged weight sync:
        #    WAKE(["weights"], resume=False) -> publish(v1, resume=False) -> WAKE(["kv_cache"], resume=True).
        wake_w = await client.wake(["weights"], resume=False)
        assert wake_w.ok
        assert wake_w.dispatch_locked
        assert wake_w.global_version == 0
        assert wake_w.staged_policy_version is None

        publisher = SafetensorsWeightPublisher(tmp_path / "exports")
        _, sync_staged = await publisher.publish(
            adapter, client, target_version=1, resume=False
        )
        assert sync_staged.ok
        assert sync_staged.global_version == 0
        assert sync_staged.staged_policy_version == 1
        assert sync_staged.dispatch_locked

        health_staged = await client.health()
        assert health_staged["global_policy_version"] == 0
        assert health_staged["staged_policy_version"] == 1
        assert health_staged["dispatch_locked"] is True

        wake_kv = await client.wake(["kv_cache"], resume=True)
        assert wake_kv.ok
        assert wake_kv.global_version == 1
        assert wake_kv.staged_policy_version is None
        assert not wake_kv.dispatch_locked

        health_ready = await client.health()
        assert health_ready["global_policy_version"] == 1
        assert health_ready["staged_policy_version"] is None
        assert health_ready["dispatch_locked"] is False

        # 5. Collect v1 rollout after wake and verify zero-staleness weight parity with Learner v1!
        group_v1 = await pworker.execute_problem(problem, group_id="colocate-g1")
        assert group_v1 is not None and len(group_v1.rollout_refs) == 4
        assert group_v1.min_policy_version == 1 and group_v1.max_policy_version == 1

        metrics_v2 = learner.train_step(group_v1.rollout_refs)
        assert metrics_v2.policy_version_before == 1 and metrics_v2.policy_version_after == 2
        assert metrics_v2.zero_staleness_logprob_abs_diff_mean is not None
        assert metrics_v2.zero_staleness_logprob_abs_diff_mean < 0.15

        print(
            f"\n[M2-2 Layer 4 Colocate E2E] vram_before_sleep={vram_before_sleep_mib} MiB, "
            f"vram_after_sleep={vram_after_sleep_mib} MiB, "
            f"released={vram_released_mib} MiB, "
            f"post_wake_v1_zero_staleness_diff_mean={metrics_v2.zero_staleness_logprob_abs_diff_mean:.4f}"
        )
    finally:
        await client.close()
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
