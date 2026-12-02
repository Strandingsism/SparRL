"""Generic RolloutStore abstraction, thread-safe in-memory store, and atomic disk store."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import json
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from sparrl.core.types import RolloutRecord
from sparrl.protocol.tito import TokenVersionSpan


def validate_rollout_record(record: RolloutRecord) -> None:
    """Validate structural invariants of a RolloutRecord before persisting it."""
    seq_len = len(record.token_ids)
    if len(record.loss_mask) != seq_len:
        raise ValueError(
            f"loss_mask len {len(record.loss_mask)} != token_ids len {seq_len}"
        )
    active_count = sum(1 for m in record.loss_mask if m == 1)
    if record.sampling_logprobs is not None and len(record.sampling_logprobs) != active_count:
        raise ValueError(
            f"sampling_logprobs len {len(record.sampling_logprobs)} != active tokens {active_count}"
        )
    for key, arr in record.extras.items():
        if arr.shape[0] != active_count:
            raise ValueError(
                f"Extra '{key}' axis-0 len {arr.shape[0]} != active tokens {active_count}"
            )
    for span in record.token_versions:
        if span.start_offset < 0 or span.start_offset + span.length > seq_len:
            raise ValueError(
                f"Global TokenVersionSpan {span} out of bounds for token_ids len {seq_len}"
            )


class RolloutStore(ABC):
    """Data-plane payload store decoupling bulky trajectory arrays from control flow."""

    @abstractmethod
    def put(self, record: RolloutRecord) -> str:
        """Persist a RolloutRecord and return its lightweight reference ID."""

    @abstractmethod
    def get(self, rollout_id: str) -> RolloutRecord:
        """Retrieve a single RolloutRecord by reference ID."""

    @abstractmethod
    def get_batch(self, rollout_ids: Sequence[str]) -> list[RolloutRecord]:
        """Retrieve multiple RolloutRecords in order."""

    @abstractmethod
    def release(self, rollout_ids: Sequence[str]) -> None:
        """Release consumed rollout references."""

    @abstractmethod
    def clear(self) -> int:
        """Delete all stored records and return how many committed records were removed."""

    @abstractmethod
    def __len__(self) -> int:
        """Return number of live stored records."""


class InMemoryRolloutStore(RolloutStore):
    """Thread-safe in-memory RolloutStore with strict schema validation on write."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, RolloutRecord] = {}

    def put(self, record: RolloutRecord) -> str:
        validate_rollout_record(record)
        with self._lock:
            if record.rollout_id in self._records:
                raise ValueError(f"Duplicate rollout_id '{record.rollout_id}' in store")
            self._records[record.rollout_id] = record
        return record.rollout_id

    def get(self, rollout_id: str) -> RolloutRecord:
        with self._lock:
            if rollout_id not in self._records:
                raise KeyError(f"Unknown rollout_id '{rollout_id}'")
            return self._records[rollout_id]

    def get_batch(self, rollout_ids: Sequence[str]) -> list[RolloutRecord]:
        with self._lock:
            out: list[RolloutRecord] = []
            for rid in rollout_ids:
                if rid not in self._records:
                    raise KeyError(f"Unknown rollout_id '{rid}'")
                out.append(self._records[rid])
            return out

    def release(self, rollout_ids: Sequence[str]) -> None:
        with self._lock:
            for rid in rollout_ids:
                self._records.pop(rid, None)

    def clear(self) -> int:
        with self._lock:
            removed = len(self._records)
            self._records.clear()
            return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


def _validate_safe_rollout_id(rollout_id: str) -> str:
    if (
        not rollout_id
        or "/" in rollout_id
        or "\\" in rollout_id
        or ".." in rollout_id
        or rollout_id.startswith(".")
    ):
        raise ValueError(f"Unsafe rollout_id for disk persistence: {rollout_id!r}")
    return rollout_id


_META_SUFFIX = ".meta.json"
_REQUIRED_META_KEYS = frozenset(
    {
        "rollout_id",
        "group_id",
        "problem_id",
        "parent_rollout_id",
        "finish_reason",
        "reward",
        "rollout_start_ts",
        "has_sampling_logprobs",
        "advantage_kind",
        "advantage_scalar",
        "extra_keys",
        "token_versions",
        "min_policy_version",
        "max_policy_version",
        "turn_boundaries",
    }
)


class DiskRolloutStore(RolloutStore):
    """Crash-safe disk RolloutStore using strict two-phase write (.npz then .meta.json).

    Commit contract:
    - put() atomically writes <rollout_id>.npz first, then atomically writes <rollout_id>.meta.json.
    - A record is considered committed if and only if <rollout_id>.meta.json exists, parses validly,
      and its paired <rollout_id>.npz exists.
    - __init__() runs cleanup_orphans() to remove stray *.tmp files, orphan *.npz files, and
      broken/unpaired *.meta.json files, rebuilding the live index from committed markers.
    - release() and clear() delete .meta.json first (revoking the commit marker) before .npz.
    """

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._index: dict[str, tuple[Path, Path]] = {}
        self.last_cleanup_stats = self.cleanup_orphans()

    def _paths_for(self, rollout_id: str) -> tuple[Path, Path]:
        safe_id = _validate_safe_rollout_id(rollout_id)
        return (
            self.store_dir / f"{safe_id}{_META_SUFFIX}",
            self.store_dir / f"{safe_id}.npz",
        )

    def cleanup_orphans(self) -> dict[str, int]:
        """Sweep stray .tmp, orphan .npz, and corrupt/unpaired .meta.json files; rebuild index."""
        stats = {"tmp": 0, "orphan_npz": 0, "broken_meta": 0}
        with self._lock:
            self._index.clear()
            valid_stems: set[str] = set()

            # 1. Remove any leftover temporary files from interrupted atomic writes.
            for entry in list(self.store_dir.iterdir()):
                if entry.is_file() and entry.name.endswith(".tmp"):
                    entry.unlink(missing_ok=True)
                    stats["tmp"] += 1

            # 2. Validate commit markers (.meta.json) and verify paired .npz exists.
            for entry in list(self.store_dir.iterdir()):
                if not (entry.is_file() and entry.name.endswith(_META_SUFFIX)):
                    continue
                stem = entry.name[: -len(_META_SUFFIX)]
                npz_path = self.store_dir / f"{stem}.npz"
                meta = self._try_read_meta(entry)
                if (
                    meta is None
                    or not npz_path.is_file()
                    or meta.get("rollout_id") != stem
                ):
                    entry.unlink(missing_ok=True)
                    stats["broken_meta"] += 1
                    continue
                valid_stems.add(stem)
                self._index[stem] = (entry, npz_path)

            # 3. Remove any .npz lacking a valid committed .meta.json marker.
            for entry in list(self.store_dir.iterdir()):
                if not (entry.is_file() and entry.name.endswith(".npz")):
                    continue
                stem = entry.name[:-4]
                if stem not in valid_stems:
                    entry.unlink(missing_ok=True)
                    stats["orphan_npz"] += 1

        return stats

    @staticmethod
    def _try_read_meta(meta_path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if not _REQUIRED_META_KEYS.issubset(data.keys()):
            return None
        return data

    def put(self, record: RolloutRecord) -> str:
        validate_rollout_record(record)
        meta_path, npz_path = self._paths_for(record.rollout_id)
        with self._lock:
            if record.rollout_id in self._index:
                raise ValueError(f"Duplicate rollout_id '{record.rollout_id}' in store")

            arrays: dict[str, np.ndarray] = {
                "token_ids": np.asarray(record.token_ids, dtype=np.int64),
                "loss_mask": np.asarray(record.loss_mask, dtype=np.uint8),
            }
            if record.sampling_logprobs is not None:
                arrays["sampling_logprobs"] = np.asarray(
                    record.sampling_logprobs, dtype=np.float32
                )

            if record.advantage is None:
                adv_kind = "none"
                adv_scalar: float | None = None
            elif isinstance(record.advantage, np.ndarray):
                adv_kind = "array"
                adv_scalar = None
                arrays["advantage_arr"] = record.advantage.astype(np.float32, copy=False)
            else:
                adv_kind = "scalar"
                adv_scalar = float(record.advantage)

            extra_keys = sorted(record.extras.keys())
            for k in extra_keys:
                arrays[f"extra__{k}"] = np.asarray(record.extras[k])

            meta: dict[str, Any] = {
                "rollout_id": record.rollout_id,
                "group_id": record.group_id,
                "problem_id": record.problem_id,
                "parent_rollout_id": record.parent_rollout_id,
                "finish_reason": record.finish_reason,
                "reward": float(record.reward),
                "rollout_start_ts": float(record.rollout_start_ts),
                "has_sampling_logprobs": record.sampling_logprobs is not None,
                "advantage_kind": adv_kind,
                "advantage_scalar": adv_scalar,
                "extra_keys": extra_keys,
                "token_versions": [
                    {
                        "start_offset": int(s.start_offset),
                        "length": int(s.length),
                        "policy_version": int(s.policy_version),
                    }
                    for s in record.token_versions
                ],
                "min_policy_version": record.min_policy_version,
                "max_policy_version": record.max_policy_version,
                "turn_boundaries": [int(b) for b in record.turn_boundaries],
            }

            # Phase 1: Atomically persist binary tensor payload (.npz).
            tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
            with tmp_npz.open("wb") as f_npz:
                np.savez(f_npz, **arrays)
            os.replace(tmp_npz, npz_path)

            # Phase 2: Atomically persist commit marker (.meta.json).
            tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_meta, meta_path)

            self._index[record.rollout_id] = (meta_path, npz_path)
        return record.rollout_id

    def get(self, rollout_id: str) -> RolloutRecord:
        with self._lock:
            if rollout_id not in self._index:
                raise KeyError(f"Unknown rollout_id '{rollout_id}'")
            meta_path, npz_path = self._index[rollout_id]
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(npz_path, allow_pickle=False) as data:
                token_ids = data["token_ids"].astype(np.int64).tolist()
                loss_mask = data["loss_mask"].astype(np.int64).tolist()
                slps = (
                    data["sampling_logprobs"].astype(np.float32).copy()
                    if meta["has_sampling_logprobs"]
                    else None
                )
                adv_kind = meta["advantage_kind"]
                if adv_kind == "none":
                    advantage: float | np.ndarray | None = None
                elif adv_kind == "array":
                    advantage = data["advantage_arr"].astype(np.float32).copy()
                else:
                    advantage = float(meta["advantage_scalar"])
                extras = {
                    k: data[f"extra__{k}"].copy() for k in meta["extra_keys"]
                }

        versions = [
            TokenVersionSpan(
                start_offset=int(s["start_offset"]),
                length=int(s["length"]),
                policy_version=int(s["policy_version"]),
            )
            for s in meta["token_versions"]
        ]
        return RolloutRecord(
            rollout_id=str(meta["rollout_id"]),
            group_id=str(meta["group_id"]),
            problem_id=str(meta["problem_id"]),
            parent_rollout_id=meta["parent_rollout_id"],
            token_ids=token_ids,
            loss_mask=loss_mask,
            sampling_logprobs=slps,
            token_versions=versions,
            finish_reason=str(meta["finish_reason"]),
            reward=float(meta["reward"]),
            rollout_start_ts=float(meta["rollout_start_ts"]),
            advantage=advantage,
            extras=extras,
            min_policy_version=meta["min_policy_version"],
            max_policy_version=meta["max_policy_version"],
            turn_boundaries=[int(b) for b in meta["turn_boundaries"]],
        )

    def get_batch(self, rollout_ids: Sequence[str]) -> list[RolloutRecord]:
        return [self.get(rid) for rid in rollout_ids]

    def release(self, rollout_ids: Sequence[str]) -> None:
        with self._lock:
            for rid in rollout_ids:
                paths = self._index.pop(rid, None)
                if paths is not None:
                    meta_path, npz_path = paths
                    # Revoke commit marker first, then delete data file.
                    meta_path.unlink(missing_ok=True)
                    npz_path.unlink(missing_ok=True)

    def clear(self) -> int:
        with self._lock:
            removed = len(self._index)
            for meta_path, npz_path in self._index.values():
                meta_path.unlink(missing_ok=True)
                npz_path.unlink(missing_ok=True)
            self._index.clear()
        self.cleanup_orphans()
        return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)
