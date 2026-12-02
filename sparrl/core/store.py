"""Generic RolloutStore abstraction and in-memory backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from sparrl.core.types import RolloutRecord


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
    def __len__(self) -> int:
        """Return number of live stored records."""


class InMemoryRolloutStore(RolloutStore):
    """Single-process in-memory RolloutStore with strict schema validation on write."""

    def __init__(self) -> None:
        self._records: dict[str, RolloutRecord] = {}

    def put(self, record: RolloutRecord) -> str:
        if record.rollout_id in self._records:
            raise ValueError(f"Duplicate rollout_id '{record.rollout_id}' in store")
        seq_len = len(record.token_ids)
        if len(record.loss_mask) != seq_len:
            raise ValueError(
                f"loss_mask len {len(record.loss_mask)} != token_ids len {seq_len}"
            )
        active_count = sum(1 for m in record.loss_mask if m == 1)
        if len(record.sampling_logprobs) != active_count:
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
        self._records[record.rollout_id] = record
        return record.rollout_id

    def get(self, rollout_id: str) -> RolloutRecord:
        if rollout_id not in self._records:
            raise KeyError(f"Unknown rollout_id '{rollout_id}'")
        return self._records[rollout_id]

    def get_batch(self, rollout_ids: Sequence[str]) -> list[RolloutRecord]:
        return [self.get(rid) for rid in rollout_ids]

    def release(self, rollout_ids: Sequence[str]) -> None:
        for rid in rollout_ids:
            self._records.pop(rid, None)

    def __len__(self) -> int:
        return len(self._records)
