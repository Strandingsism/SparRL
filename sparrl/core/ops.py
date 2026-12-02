"""Generic runtime config, hot-reload watcher, and clean-restart checkpoint recovery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any

import torch

from sparrl.core.client import RolloutClient
from sparrl.core.store import RolloutStore
from sparrl.protocol.tito import WeightSyncReport

if TYPE_CHECKING:
    from sparrl.core.controller import CurriculumSampler
    from sparrl.core.learner import Learner


def _require_int(name: str, val: Any, *, allow_none: bool = False) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int, got {type(val).__name__} ({val!r})")


@dataclass
class RuntimeConfig:
    """Mutable runtime orchestration settings validated at init and weight-sync reload."""

    max_inflight_problems: int = 4
    ready_queue_watermark: int = 4
    groups_per_step: int = 1
    group_size: int = 4
    min_valid_group_size: int = 2
    max_staleness: int | None = 4
    weight_sync_interval: int = 1

    def validate(self) -> None:
        _require_int("max_inflight_problems", self.max_inflight_problems)
        _require_int("ready_queue_watermark", self.ready_queue_watermark)
        _require_int("groups_per_step", self.groups_per_step)
        _require_int("group_size", self.group_size)
        _require_int("min_valid_group_size", self.min_valid_group_size)
        _require_int("max_staleness", self.max_staleness, allow_none=True)
        _require_int("weight_sync_interval", self.weight_sync_interval)
        if self.max_inflight_problems < 1:
            raise ValueError(
                f"max_inflight_problems must be >= 1, got {self.max_inflight_problems}"
            )
        if self.ready_queue_watermark < 1:
            raise ValueError(
                f"ready_queue_watermark must be >= 1, got {self.ready_queue_watermark}"
            )
        if self.groups_per_step < 1:
            raise ValueError(f"groups_per_step must be >= 1, got {self.groups_per_step}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")
        if self.min_valid_group_size < 1 or self.min_valid_group_size > self.group_size:
            raise ValueError(
                f"min_valid_group_size ({self.min_valid_group_size}) must be in "
                f"[1, group_size={self.group_size}]"
            )
        if self.weight_sync_interval < 1:
            raise ValueError(
                f"weight_sync_interval must be >= 1, got {self.weight_sync_interval}"
            )
        if self.max_staleness is not None:
            if self.max_staleness < 0:
                raise ValueError(
                    f"max_staleness must be >= 0 or None, got {self.max_staleness}"
                )
            if self.weight_sync_interval > self.max_staleness + 1:
                raise ValueError(
                    f"Invalid async config: weight_sync_interval ({self.weight_sync_interval}) "
                    f"must be <= max_staleness + 1 ({self.max_staleness + 1}) to avoid livelock"
                )


_RUNTIME_CONFIG_FIELDS = frozenset(f.name for f in fields(RuntimeConfig))


class RuntimeConfigWatcher:
    """Watches a JSON RuntimeConfig file and reloads validated changes at weight-sync points.

    Rejects invalid JSON, unknown keys, or RuntimeConfig.validate() failures without mutating
    the currently active configuration.
    """

    def __init__(self, path: str | Path, initial_config: RuntimeConfig) -> None:
        initial_config.validate()
        self.path = Path(path)
        self._current = initial_config
        self._last_mtime_ns: int | None = None
        self._last_raw_bytes: bytes | None = None
        self.last_error: str | None = None
        if self.path.exists():
            self._last_mtime_ns = self.path.stat().st_mtime_ns
            self._last_raw_bytes = self.path.read_bytes()

    @property
    def current(self) -> RuntimeConfig:
        return self._current

    def maybe_reload(self) -> RuntimeConfig | None:
        """Reload and return a validated RuntimeConfig if the file changed, else None."""
        if not self.path.exists():
            return None
        try:
            st = self.path.stat()
            raw = self.path.read_bytes()
        except OSError as exc:
            self.last_error = str(exc)
            return None

        if st.st_mtime_ns == self._last_mtime_ns and raw == self._last_raw_bytes:
            return None
        self._last_mtime_ns = st.st_mtime_ns
        self._last_raw_bytes = raw

        try:
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("RuntimeConfig JSON root must be an object")
            unknown = set(parsed.keys()) - _RUNTIME_CONFIG_FIELDS
            if unknown:
                raise ValueError(f"Unknown RuntimeConfig keys: {sorted(unknown)}")
            merged: dict[str, Any] = asdict(self._current)
            merged.update(parsed)
            candidate = RuntimeConfig(**merged)
            candidate.validate()
        except Exception as exc:
            self.last_error = str(exc)
            return None

        self._current = candidate
        self.last_error = None
        return candidate


@dataclass(frozen=True)
class RestoredCheckpointState:
    """Metadata returned by RecoveryCheckpointManager.restore()."""

    checkpoint_dir: Path
    global_step: int
    policy_version: int
    problem_cursor: int
    completed_problem_ids: list[str]
    cleared_store_records: int
    sync_report: WeightSyncReport | None


class RecoveryCheckpointManager:
    """Step-boundary checkpoint writer and clean-restart recovery orchestrator.

    Recovery assumes both Learner and the inference gateway start cleanly together:
    1. Restore model weights, optimizer state, step/version counters, and curriculum cursor
       from the latest committed ckpt_step_{N}/.
    2. Clear abandoned unconsumed rollout records from the RolloutStore.
    3. Verify via health() that the inference gateway is freshly started at v0 (unlocked,
       no staged version), then align gateway weights/version to N when N > 0.
    """

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._latest_path = self.checkpoint_dir / "latest.json"

    def save(
        self,
        learner: Learner,
        *,
        curriculum: CurriculumSampler | None = None,
        completed_problem_ids: Sequence[str] = (),
    ) -> Path:
        """Atomically persist step-boundary checkpoint and advance latest.json."""
        step = int(learner.global_step)
        version = int(learner.policy_version)
        ckpt_name = f"ckpt_step_{step}"
        final_dir = self.checkpoint_dir / ckpt_name
        tmp_dir = self.checkpoint_dir / f"{ckpt_name}.tmp"

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=False)

        try:
            learner.model_adapter.export_safetensors(tmp_dir / "model.safetensors")
            torch.save(learner.optimizer.state_dict(), tmp_dir / "optimizer.pt")
            state_payload = {
                "global_step": step,
                "policy_version": version,
                "problem_cursor": int(curriculum.cursor) if curriculum is not None else 0,
                "completed_problem_ids": list(completed_problem_ids),
            }
            (tmp_dir / "controller_state.json").write_text(
                json.dumps(state_payload, indent=2), encoding="utf-8"
            )

            # Atomically replace target checkpoint directory.
            old_dir = self.checkpoint_dir / f"{ckpt_name}.old"
            if old_dir.exists():
                shutil.rmtree(old_dir)
            if final_dir.exists():
                os.replace(final_dir, old_dir)
            os.replace(tmp_dir, final_dir)
            if old_dir.exists():
                shutil.rmtree(old_dir)

            # Atomically update latest.json commit pointer.
            latest_payload = {
                "checkpoint_name": ckpt_name,
                "global_step": step,
                "policy_version": version,
            }
            tmp_latest = self._latest_path.with_name(self._latest_path.name + ".tmp")
            tmp_latest.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
            os.replace(tmp_latest, self._latest_path)
        except BaseException:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        return final_dir

    def latest_checkpoint_dir(self) -> Path | None:
        if not self._latest_path.exists():
            return None
        meta = json.loads(self._latest_path.read_text(encoding="utf-8"))
        ckpt_dir = self.checkpoint_dir / str(meta["checkpoint_name"])
        return ckpt_dir if ckpt_dir.is_dir() else None

    async def restore(
        self,
        learner: Learner,
        store: RolloutStore,
        *,
        client: RolloutClient | None = None,
        curriculum: CurriculumSampler | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> RestoredCheckpointState:
        """Restore Learner, clear stale store records, and align a freshly restarted gateway."""
        ckpt_dir = (
            Path(checkpoint_path).resolve()
            if checkpoint_path is not None
            else self.latest_checkpoint_dir()
        )
        if ckpt_dir is None or not ckpt_dir.is_dir():
            raise FileNotFoundError(
                f"No committed checkpoint found under {self.checkpoint_dir}"
            )

        state = json.loads(
            (ckpt_dir / "controller_state.json").read_text(encoding="utf-8")
        )
        step = int(state["global_step"])
        version = int(state["policy_version"])
        cursor = int(state["problem_cursor"])
        completed = [str(x) for x in state.get("completed_problem_ids", [])]

        model_path = (ckpt_dir / "model.safetensors").resolve()
        opt_path = (ckpt_dir / "optimizer.pt").resolve()

        # Fail fast before mutating learner or clearing store if gateway is not freshly at v0.
        if client is not None:
            health = await client.health()
            gw_ver = health.get("global_policy_version")
            gw_locked = bool(health.get("dispatch_locked", False))
            gw_staged = health.get("staged_policy_version")
            if gw_ver != 0 or gw_locked or gw_staged is not None:
                raise RuntimeError(
                    "Clean-restart recovery requires a fresh inference gateway at v0 "
                    f"(unlocked, no staged version), got health={health}"
                )

        learner.model_adapter.load_safetensors(model_path)
        opt_state = torch.load(opt_path, map_location=learner.device, weights_only=True)
        learner.optimizer.load_state_dict(opt_state)
        learner.global_step = step
        learner.policy_version = version

        if curriculum is not None:
            curriculum.set_cursor(cursor)

        cleared = store.clear()

        sync_report: WeightSyncReport | None = None
        if client is not None and version > 0:
            sync_report = await client.sync_weights(
                target_version=version,
                source_uri=str(model_path),
            )
            if (
                not sync_report.ok
                or sync_report.global_version != version
                or sync_report.dispatch_locked
            ):
                raise RuntimeError(
                    f"Failed to align inference gateway to checkpoint version {version}: "
                    f"{sync_report}"
                )

        return RestoredCheckpointState(
            checkpoint_dir=ckpt_dir,
            global_step=step,
            policy_version=version,
            problem_cursor=cursor,
            completed_problem_ids=completed,
            cleared_store_records=cleared,
            sync_report=sync_report,
        )
