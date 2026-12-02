"""Generic synchronous Controller orchestrating curriculum sampling, rollout, update, and sync."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sparrl.core.client import RolloutClient
from sparrl.core.learner import Learner, SafetensorsWeightPublisher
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

        for prob in problems:
            res = await self.problem_worker.execute_problem(prob)
            if res is None or not res.rollout_refs:
                continue
            if (
                self.max_staleness is not None
                and res.min_policy_version is not None
                and (self.learner.policy_version - res.min_policy_version)
                > self.max_staleness
            ):
                self.learner.store.release(res.rollout_refs)
                continue
            groups.append(res)
            rollout_refs.extend(res.rollout_refs)

        if not rollout_refs:
            raise RuntimeError(
                "No eligible rollouts collected for synchronous training step"
            )

        metrics = self.learner.train_step(rollout_refs)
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
