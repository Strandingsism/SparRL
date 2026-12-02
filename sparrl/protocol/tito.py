"""Standalone TITO and control-plane HTTP schemas (zero cross-repo imports)."""

from __future__ import annotations

from enum import StrEnum

import msgspec


class FinishReason(StrEnum):
    STOP = "STOP"
    LENGTH = "LENGTH"
    PREEMPTED = "PREEMPTED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class PauseMode(StrEnum):
    PREEMPT_RETURN = "preempt_return"
    RETRACT_RESUME = "retract_resume"


class SamplingParams(msgspec.Struct, kw_only=True):
    """Sampling hyperparameters transmitted over the TITO HTTP protocol."""

    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_token_ids: list[int] = msgspec.field(default_factory=list)
    seeds: list[int] | None = None
    return_top_logprobs: int = 0

    def validate(self, num_branches: int = 1) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError(f"top_k must be -1 or >= 1, got {self.top_k}")
        if self.return_top_logprobs < 0:
            raise ValueError(
                f"return_top_logprobs must be >= 0, got {self.return_top_logprobs}"
            )
        if self.return_top_logprobs > 0:
            if self.temperature == 0.0:
                raise ValueError(
                    "return_top_logprobs > 0 requires stochastic sampling (temperature > 0.0)"
                )
            if self.top_p < 1.0 or self.top_k != -1:
                raise ValueError(
                    "return_top_logprobs > 0 currently requires unfiltered sampling "
                    "(top_p == 1.0 and top_k == -1)"
                )
        if self.seeds is not None and len(self.seeds) != num_branches:
            raise ValueError(
                f"len(seeds)={len(self.seeds)} must match num_branches={num_branches}"
            )


class TokenVersionSpan(msgspec.Struct, kw_only=True):
    """Run-length encoding of policy versions across generated token spans."""

    start_offset: int
    length: int
    policy_version: int


class GenerateReq(msgspec.Struct, kw_only=True):
    """Token-in generation request supporting native n=G atomic forking."""

    req_id: str
    rollout_ids: list[str]
    token_ids: list[int]
    n: int = 1
    parent_rollout_id: str | None = None
    group_id: str | None = None
    rollout_start_ts: float = 0.0
    sampling_params: SamplingParams = msgspec.field(default_factory=SamplingParams)
    loop_budget: int | None = None
    return_routing_trace: bool = False
    return_model_logprobs: bool = False
    deterministic: bool = True


class BranchOutput(msgspec.Struct, kw_only=True):
    """Generation output for a single rollout branch."""

    rollout_id: str
    output_token_ids: list[int]
    sampling_logprobs: list[float]
    token_versions: list[TokenVersionSpan]
    finish_reason: FinishReason
    model_logprobs: list[float] | None = None
    branch_routing_trace: bytes | None = None
    top_logprob_k: int = 0
    top_logprob_ids: bytes | None = None
    top_logprob_vals: bytes | None = None
    support_complete: bytes | None = None


class GenerateResp(msgspec.Struct, kw_only=True):
    """Token-out generation response."""

    req_id: str
    group_id: str | None
    branches: list[BranchOutput]
    shared_prefix_routing_trace: bytes | None = None
    error_msg: str | None = None


class SyncWeightsReq(msgspec.Struct, kw_only=True):
    """HTTP control payload for /v1/control/update_weights."""

    target_policy_version: int
    source_uri: str
    pause_mode: PauseMode = PauseMode.PREEMPT_RETURN
    preempt_waiting: bool = True
    resume: bool = True


class WeightSyncReport(msgspec.Struct, kw_only=True):
    """HTTP response payload returned by /v1/control/update_weights."""

    ok: bool
    target_version: int
    global_version: int
    dispatch_locked: bool
    resumed_replicas: list[str]
    failed_replicas: dict[str, str]
    drained_preempted_ids: list[str]
    undrained_preempted_ids: list[str]
    error_msg: str | None = None
    staged_policy_version: int | None = None


class SleepReq(msgspec.Struct, kw_only=True):
    """HTTP control payload for /v1/control/sleep."""

    tags: list[str]
    pause_mode: PauseMode = PauseMode.PREEMPT_RETURN
    preempt_waiting: bool = True


class WakeReq(msgspec.Struct, kw_only=True):
    """HTTP control payload for /v1/control/wake."""

    tags: list[str]
    resume: bool = True


class SleepWakeReport(msgspec.Struct, kw_only=True):
    """HTTP response payload returned by /v1/control/sleep and /v1/control/wake."""

    ok: bool
    tags: list[str]
    global_version: int
    staged_policy_version: int | None
    dispatch_locked: bool
    failed_replicas: dict[str, str]
    error_msg: str | None = None
