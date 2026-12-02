"""End-to-end local 12GB vertical slice: independent RollInfer HTTP server + SparRL Qwen3-0.6B."""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import pytest
from tokenizers import Tokenizer
import torch

from sparrl.core.client import HttpRolloutClient
from sparrl.core.controller import CurriculumSampler, SyncController
from sparrl.core.learner import Learner, LearnerConfig, SafetensorsWeightPublisher
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import InMemoryRolloutStore
from sparrl.core.types import ProblemSpec, decode_branch_extras
from sparrl.models.qwen import QwenModelAdapter
from sparrl.plugins.algos.score_centering import build_score_centering_grpo
from sparrl.plugins.envs.simple_verify import make_simple_verify_env
from sparrl.protocol.tito import GenerateReq, SamplingParams

MODEL_DIR = Path("/home/kevin/ai-infra/models/Qwen3-0.6B")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_for_server(
    client: HttpRolloutClient, proc: subprocess.Popen, timeout_sec: float = 90.0
) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    last_health: dict | None = None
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
async def test_m2_1_qwen3_06b_single_gpu_sync_update_and_v1_effect(
    tmp_path: Path,
) -> None:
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
        "64",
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
        health_v0 = await _wait_for_server(client, proc, timeout_sec=90.0)
        assert health_v0["global_policy_version"] == 0

        tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        prompt_text = (
            "<|im_start|>user\nList one short integer between 1 and 10.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        prompt_ids = tokenizer.encode(prompt_text).ids

        # Fixed prefix probe at v0 (before training update) to verify BF16 weight change at v1.
        probe_prefix = prompt_ids[: min(len(prompt_ids), 12)]
        probe_req_v0 = GenerateReq(
            req_id="probe-v0",
            rollout_ids=["probe-v0-b0"],
            token_ids=list(probe_prefix),
            n=1,
            sampling_params=SamplingParams(
                max_new_tokens=1,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seeds=[777],
                return_top_logprobs=128,
            ),
        )
        probe_resp_v0 = await client.generate(probe_req_v0)
        assert probe_resp_v0.branches[0].token_versions[0].policy_version == 0
        v0_extras = decode_branch_extras(probe_resp_v0.branches[0])
        v0_top_ids = v0_extras["top_logprob_ids"][0]
        v0_top_vals = v0_extras["top_logprob_vals"][0]
        v0_lp_map = {int(tid): float(val) for tid, val in zip(v0_top_ids, v0_top_vals, strict=True)}

        # Instantiate SparRL standalone differentiable Qwen3-0.6B + momentum-free SGD.
        torch.cuda.reset_peak_memory_stats()
        model_adapter = QwenModelAdapter.from_pretrained(
            MODEL_DIR, device="cuda", dtype=torch.bfloat16
        )
        algorithm = build_score_centering_grpo(
            top_k_logprobs=128,
            is_mode="none",
            normalize_std=False,
            chunk_size=128,
        )

        # Deterministic mixed-reward rule on fixed prompt/seeds guaranteeing both + and - advantages.
        import threading

        seen_lock = threading.Lock()
        seen_hashes: list[int] = []

        def _mixed_deterministic_rule(
            _prob: ProblemSpec, _text: str, resp_toks: list[int]
        ) -> float:
            # Thread-safe deterministic split guaranteeing both positive and negative advantages.
            with seen_lock:
                idx = len(seen_hashes)
                seen_hashes.append(sum(resp_toks))
            return 1.0 if idx < 2 else 0.0

        env_plugin = make_simple_verify_env(
            name="m2_1_fixed_mixed", custom_rule=_mixed_deterministic_rule
        )
        store = InMemoryRolloutStore()
        rollout_cfg = RolloutConfig(
            group_size=4,
            min_valid_group_size=4,
            max_new_tokens=32,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seeds=(101, 102, 103, 104),
            deterministic=True,
        )
        rollout_worker = RolloutWorker(
            client=client,
            algorithm=algorithm,
            decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        )
        problem_worker = ProblemWorker(
            rollout_worker=rollout_worker,
            store=store,
            env_plugin=env_plugin,
            algorithm=algorithm,
            config=rollout_cfg,
        )
        learner = Learner(
            model_adapter=model_adapter,
            algorithm=algorithm,
            store=store,
            device="cuda",
            config=LearnerConfig(
                learning_rate=5e-2,
                optimizer_type="sgd",
                max_grad_norm=1.0,
                logprob_diag_chunk_size=128,
                track_param_delta=True,
            ),
            initial_policy_version=0,
        )
        publisher = SafetensorsWeightPublisher(export_dir=tmp_path / "exports")
        problem = ProblemSpec(
            problem_id="m2-1-p0",
            prompt_token_ids=prompt_ids,
            prompt_text=prompt_text,
        )
        controller = SyncController(
            curriculum=CurriculumSampler([problem]),
            problem_worker=problem_worker,
            learner=learner,
            client=client,
            publisher=publisher,
            problems_per_step=1,
        )

        # Execute 1 complete vertical-slice sync step (v0 rollout -> update -> sync v1).
        step_res = await controller.run_step(sync_weights=True)
        m = step_res.metrics
        assert step_res.sync_report is not None and step_res.sync_report.ok
        assert step_res.sync_report.global_version == 1
        assert m.policy_version_before == 0 and m.policy_version_after == 1
        assert m.num_rollouts == 4 and m.num_active_tokens > 0
        # 1. Explicit mixed positive and negative advantages.
        assert m.min_advantage < 0.0 < m.max_advantage
        # 2. Next-Token Shift alignment verified via pre-update zero-staleness logprob diff.
        assert m.zero_staleness_logprob_abs_diff_mean is not None
        assert m.zero_staleness_logprob_abs_diff_mean < 0.15
        # 3. Learner weights genuinely updated.
        assert m.param_delta_norm > 0.0
        assert len(store) == 0

        # 4. Same-prefix deterministic probe at v1 under identical cold cache state (BEFORE new v1 rollouts):
        # proves the BF16 weight update actually took effect on the RollInfer inference side.
        probe_req_v1 = GenerateReq(
            req_id="probe-v1",
            rollout_ids=["probe-v1-b0"],
            token_ids=list(probe_prefix),
            n=1,
            sampling_params=SamplingParams(
                max_new_tokens=1,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seeds=[777],
                return_top_logprobs=128,
            ),
        )
        probe_resp_v1 = await client.generate(probe_req_v1)
        assert probe_resp_v1.branches[0].token_versions[0].policy_version == 1
        v1_extras = decode_branch_extras(probe_resp_v1.branches[0])
        v1_lp_map = {
            int(tid): float(val)
            for tid, val in zip(
                v1_extras["top_logprob_ids"][0],
                v1_extras["top_logprob_vals"][0],
                strict=True,
            )
        }
        shared_ids = set(v0_lp_map.keys()) & set(v1_lp_map.keys())
        assert shared_ids, "Expected overlapping top-128 tokens between v0 and v1 probes"
        max_probe_delta = max(abs(v1_lp_map[tid] - v0_lp_map[tid]) for tid in shared_ids)
        assert max_probe_delta > 1e-4, (
            f"Expected measurable BF16 inference logprob shift after weight sync, "
            f"got max_probe_delta={max_probe_delta:.6g}"
        )

        # 5. Verify next n=4 rollout group reports policy_version == 1 on every branch.
        next_records = await rollout_worker.run_group_single_turn(
            problem=problem, env_plugin=env_plugin, cfg=rollout_cfg, group_id="post-sync-v1"
        )
        assert len(next_records) == 4
        for rec in next_records:
            assert rec.min_policy_version == 1 and rec.max_policy_version == 1
            assert all(sp.policy_version == 1 for sp in rec.token_versions)

        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        smi_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        print(
            f"\n[M2-1 E2E] zero_staleness_diff_mean={m.zero_staleness_logprob_abs_diff_mean:.4f}, "
            f"max={m.zero_staleness_logprob_abs_diff_max:.4f}, "
            f"param_delta_norm={m.param_delta_norm:.4f}, "
            f"v0_vs_v1_probe_max_delta={max_probe_delta:.4f}, "
            f"sparrl_peak_vram={peak_gib:.2f} GiB, gpu_used_total_mib={smi_out}"
        )
    finally:
        await client.close()
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
