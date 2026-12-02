"""Generic inference client abstraction and HTTP implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx
import msgspec

from sparrl.protocol.tito import (
    GenerateReq,
    GenerateResp,
    PauseMode,
    SleepReq,
    SleepWakeReport,
    SyncWeightsReq,
    WakeReq,
    WeightSyncReport,
)


class RolloutClient(ABC):
    """Abstract async client bridging SparRL workers/publisher to an inference gateway."""

    @abstractmethod
    async def generate(self, req: GenerateReq) -> GenerateResp:
        """Execute a TITO generation request."""

    @abstractmethod
    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> WeightSyncReport:
        """Trigger inference-side weight synchronization to target_version."""

    async def sleep(
        self,
        tags: list[str],
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> SleepWakeReport:
        """Optionally offload KV cache and/or weights on the inference gateway."""
        raise NotImplementedError(f"{type(self).__name__} does not implement sleep()")

    async def wake(
        self,
        tags: list[str],
        resume: bool = True,
    ) -> SleepWakeReport:
        """Optionally wake offloaded tags and publish any staged version."""
        raise NotImplementedError(f"{type(self).__name__} does not implement wake()")

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Fetch inference gateway health and active policy version."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying transport resources."""


class HttpRolloutClient(RolloutClient):
    """Async HTTP client communicating with any TITO-compatible inference gateway."""

    def __init__(self, base_url: str, timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_sec),
            trust_env=False,
        )

    async def generate(self, req: GenerateReq) -> GenerateResp:
        payload = msgspec.json.encode(req)
        resp = await self._client.post(
            "/v1/generate",
            content=payload,
            headers={"content-type": "application/json"},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"HTTP /v1/generate failed ({resp.status_code}): {resp.text}"
            )
        return msgspec.json.decode(resp.content, type=GenerateResp)

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> WeightSyncReport:
        req = SyncWeightsReq(
            target_policy_version=target_version,
            source_uri=source_uri,
            pause_mode=pause_mode,
            preempt_waiting=preempt_waiting,
            resume=resume,
        )
        resp = await self._client.post(
            "/v1/control/update_weights",
            content=msgspec.json.encode(req),
            headers={"content-type": "application/json"},
        )
        if resp.status_code not in (200, 409, 503):
            raise RuntimeError(
                f"HTTP /v1/control/update_weights failed ({resp.status_code}): {resp.text}"
            )
        return msgspec.json.decode(resp.content, type=WeightSyncReport)

    async def sleep(
        self,
        tags: list[str],
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> SleepWakeReport:
        req = SleepReq(
            tags=list(tags),
            pause_mode=pause_mode,
            preempt_waiting=preempt_waiting,
        )
        resp = await self._client.post(
            "/v1/control/sleep",
            content=msgspec.json.encode(req),
            headers={"content-type": "application/json"},
        )
        if resp.status_code not in (200, 400, 503):
            raise RuntimeError(
                f"HTTP /v1/control/sleep failed ({resp.status_code}): {resp.text}"
            )
        return msgspec.json.decode(resp.content, type=SleepWakeReport)

    async def wake(
        self,
        tags: list[str],
        resume: bool = True,
    ) -> SleepWakeReport:
        req = WakeReq(tags=list(tags), resume=resume)
        resp = await self._client.post(
            "/v1/control/wake",
            content=msgspec.json.encode(req),
            headers={"content-type": "application/json"},
        )
        if resp.status_code not in (200, 400, 503):
            raise RuntimeError(
                f"HTTP /v1/control/wake failed ({resp.status_code}): {resp.text}"
            )
        return msgspec.json.decode(resp.content, type=SleepWakeReport)

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/v1/health")
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        await self._client.aclose()
