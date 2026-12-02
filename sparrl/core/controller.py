"""Generic synchronous and asynchronous Controllers for SparRL."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from sparrl.core.client import RolloutClient
from sparrl.core.learner import Learner, SafetensorsWeightPublisher
from sparrl.core.ops import RuntimeConfig
from sparrl.core.runtime import ProblemWorker
from sparrl.core.telemetry import StepMetrics
from sparrl.core.types import GroupResult, ProblemSpec
from sparrl.protocol.tito import WeightSyncReport


class CurriculumSampler:
    """Simple cyclic curriculum over an ordered sequence of ProblemSpecs."""

    def __init__(self, problems: Sequence[ProblemSpec]) -> None:
        if not problems:
            raise ValueError("CurriculumSampler requires at least one ProblemSpec")
        self._problems = list(problems)
        self._cursor = 0

    @property
    def cursor(self) -> int:
        return self._cursor

    def set_cursor(self, cursor: int) -> None:
        if cursor < 0:
            raise ValueError(f"cursor must be >= 0, got {cursor}")
        self._cursor = cursor

    def next_batch(self, count: int) -> list[ProblemSpec]:
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        out: list[ProblemSpec] = []
        for _ in range(count):
            out.append(self._problems[self._cursor % len(self._problems)])
            self._cursor += 1
        return out


@dataclass(frozen=True)
class SyncStepResult:
    """Output of one complete synchronous Controller iteration."""

    groups: list[GroupResult]
    metrics: StepMetrics
    sync_report: WeightSyncReport | None


@dataclass(frozen=True)
class AsyncStepResult:
    """Output of one asynchronous Controller training step."""

    groups: list[GroupResult]
    metrics: StepMetrics
    sync_report: WeightSyncReport | None


class SyncController:
    """Minimal synchronous controller driving rollout -> learner update -> weight sync."""

    def __init__(
        self,
        curriculum: CurriculumSampler,
        problem_worker: ProblemWorker,
        learner: Learner,
        client: RolloutClient,
        publisher: SafetensorsWeightPublisher,
        problems_per_step: int = 1,
        max_staleness: int | None = None,
    ) -> None:
        self.curriculum = curriculum
        self.problem_worker = problem_worker
        self.learner = learner
        self.client = client
        self.publisher = publisher
        self.problems_per_step = problems_per_step
        self.max_staleness = max_staleness

    async def run_step(self, *, sync_weights: bool = True) -> SyncStepResult:
        problems = self.curriculum.next_batch(self.problems_per_step)
        groups: list[GroupResult] = []
        rollout_refs: list[str] = []
        dropped_stale = 0

        for prob in problems:
            res = await self.problem_worker.execute_problem(
                prob, current_version_fn=lambda: self.learner.policy_version
            )
            if res is None or not res.rollout_refs:
                continue
            if (
                self.max_staleness is not None
                and res.min_policy_version is not None
                and (self.learner.policy_version - res.min_policy_version)
                > self.max_staleness
            ):
                self.learner.store.release(res.rollout_refs)
                dropped_stale += 1
                continue
            groups.append(res)
            rollout_refs.extend(res.rollout_refs)

        if not rollout_refs:
            raise RuntimeError(
                "No eligible rollouts collected for synchronous training step"
            )

        metrics = self.learner.train_step(rollout_refs)
        metrics.dropped_stale_groups = dropped_stale
        metrics.preempted_resumes = sum(g.preempted_resumes for g in groups)
        sync_report: WeightSyncReport | None = None
        if sync_weights:
            _, sync_report = await self.publisher.publish(
                model_adapter=self.learner.model_adapter,
                client=self.client,
                target_version=self.learner.policy_version,
            )

        return SyncStepResult(
            groups=groups,
            metrics=metrics,
            sync_report=sync_report,
        )


class AsyncController:
    """Async producer-consumer controller offloading blocking Learner work to a serial thread.

    - Producer coroutines run on the asyncio event loop, continuously handling HTTP responses,
      PREEMPTED continuations, and environment tool steps even while Learner backward/export runs.
    - Consumer runs learner.train_step() and model_adapter.export_safetensors() inside a single
      dedicated ThreadPoolExecutor worker so the event loop is never blocked.
    - Online hot-config reloads (when config_watcher is provided) only activate right after a
      successful weight sync so policy version lag is guaranteed to be zero.
    """

    def __init__(
        self,
        curriculum: CurriculumSampler,
        problem_worker: ProblemWorker,
        learner: Learner,
        client: RolloutClient,
        publisher: SafetensorsWeightPublisher,
        runtime_config: RuntimeConfig,
        *,
        config_watcher: Any | None = None,
    ) -> None:
        runtime_config.validate()
        self.curriculum = curriculum
        self.problem_worker = problem_worker
        self.learner = learner
        self.client = client
        self.publisher = publisher
        self.runtime_config = runtime_config
        self.config_watcher = config_watcher
        self._train_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sparrl-learner"
        )
        self._steps_since_sync = 0
        self.completed_problem_ids: list[str] = []
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._train_executor.shutdown(wait=True)

    async def run(self, num_steps: int) -> list[AsyncStepResult]:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if self._closed:
            raise RuntimeError("AsyncController is already closed")

        loop = asyncio.get_running_loop()
        cond = asyncio.Condition()
        ready_buffer: deque[GroupResult] = deque()
        active_tasks: set[asyncio.Task[None]] = set()
        stop_event = asyncio.Event()
        fatal_error: list[BaseException] = []

        async def _run_one_problem(prob: ProblemSpec) -> None:
            unclaimed_refs: list[str] = []
            try:
                rcfg = self.runtime_config
                rollout_cfg = replace(
                    self.problem_worker.config,
                    group_size=rcfg.group_size,
                    min_valid_group_size=rcfg.min_valid_group_size,
                    max_staleness=rcfg.max_staleness,
                    resume_preempted=True,
                )
                res = await self.problem_worker.execute_problem(
                    prob,
                    config_override=rollout_cfg,
                    current_version_fn=lambda: self.learner.policy_version,
                )
                if res is not None and res.rollout_refs:
                    unclaimed_refs = list(res.rollout_refs)
                    if not stop_event.is_set():
                        async with cond:
                            if not stop_event.is_set():
                                ready_buffer.append(res)
                                unclaimed_refs.clear()
                                cond.notify_all()
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                fatal_error.append(exc)
                stop_event.set()
                async with cond:
                    cond.notify_all()
            finally:
                if unclaimed_refs:
                    self.learner.store.release(unclaimed_refs)
                task = asyncio.current_task()
                if task is not None:
                    active_tasks.discard(task)
                if not stop_event.is_set():
                    try:
                        async with cond:
                            cond.notify_all()
                    except asyncio.CancelledError:
                        pass

        async def _producer_loop() -> None:
            while not stop_event.is_set():
                async with cond:
                    await cond.wait_for(
                        lambda: stop_event.is_set()
                        or (
                            len(active_tasks) < self.runtime_config.max_inflight_problems
                            and len(ready_buffer) < self.runtime_config.ready_queue_watermark
                        )
                    )
                    if stop_event.is_set():
                        break
                    prob = self.curriculum.next_batch(1)[0]
                    task = asyncio.create_task(_run_one_problem(prob))
                    active_tasks.add(task)

        producer_task = asyncio.create_task(_producer_loop())
        results: list[AsyncStepResult] = []

        try:
            for _ in range(num_steps):
                selected_groups: list[GroupResult] = []
                rollout_refs: list[str] = []
                dropped_stale = 0

                while len(selected_groups) < self.runtime_config.groups_per_step:
                    async with cond:
                        await cond.wait_for(
                            lambda: bool(ready_buffer) or bool(fatal_error)
                        )
                        if fatal_error:
                            raise fatal_error[0]
                        group = ready_buffer.popleft()
                        cond.notify_all()

                    cur_v = self.learner.policy_version
                    max_stale = self.runtime_config.max_staleness
                    if (
                        max_stale is not None
                        and group.min_policy_version is not None
                        and (cur_v - group.min_policy_version) > max_stale
                    ):
                        self.learner.store.release(group.rollout_refs)
                        dropped_stale += 1
                        continue

                    selected_groups.append(group)
                    rollout_refs.extend(group.rollout_refs)

                metrics: StepMetrics = await loop.run_in_executor(
                    self._train_executor, self.learner.train_step, rollout_refs
                )
                metrics.dropped_stale_groups = dropped_stale
                metrics.preempted_resumes = sum(g.preempted_resumes for g in selected_groups)
                self.completed_problem_ids.extend(g.problem_id for g in selected_groups)
                self._steps_since_sync += 1

                sync_report: WeightSyncReport | None = None
                if self._steps_since_sync >= self.runtime_config.weight_sync_interval:
                    target_ver = self.learner.policy_version
                    out_path = (
                        self.publisher.export_dir / f"weights_v{target_ver}.safetensors"
                    )
                    exported = await loop.run_in_executor(
                        self._train_executor,
                        self.learner.model_adapter.export_safetensors,
                        out_path,
                    )
                    sync_report = await self.publisher.sync_exported(
                        exported_path=exported,
                        client=self.client,
                        target_version=target_ver,
                    )
                    self._steps_since_sync = 0
                    if self.config_watcher is not None:
                        reloaded = self.config_watcher.maybe_reload()
                        if reloaded is not None:
                            self.runtime_config = reloaded
                            async with cond:
                                cond.notify_all()

                results.append(
                    AsyncStepResult(
                        groups=selected_groups,
                        metrics=metrics,
                        sync_report=sync_report,
                    )
                )
        finally:
            stop_event.set()
            async with cond:
                cond.notify_all()
            producer_task.cancel()
            for task in list(active_tasks):
                task.cancel()
            await asyncio.gather(producer_task, *active_tasks, return_exceptions=True)
            while ready_buffer:
                leftover = ready_buffer.popleft()
                self.learner.store.release(leftover.rollout_refs)

        return results
