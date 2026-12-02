"""Core model/algorithm/environment-agnostic SparRL orchestration and training primitives."""

from sparrl.core.client import HttpRolloutClient, RolloutClient
from sparrl.core.controller import CurriculumSampler, SyncController, SyncStepResult
from sparrl.core.learner import Learner, LearnerConfig, SafetensorsWeightPublisher
from sparrl.core.runtime import ProblemWorker, RolloutConfig, RolloutWorker
from sparrl.core.store import InMemoryRolloutStore, RolloutStore
from sparrl.core.telemetry import StepMetrics
from sparrl.core.types import (
    GroupResult,
    LossOutput,
    ProblemSpec,
    RolloutRecord,
    SequenceBatch,
    SequencePacker,
    decode_branch_extras,
    merge_branch_segment,
)

__all__ = [
    "CurriculumSampler",
    "GroupResult",
    "HttpRolloutClient",
    "InMemoryRolloutStore",
    "Learner",
    "LearnerConfig",
    "LossOutput",
    "ProblemSpec",
    "ProblemWorker",
    "RolloutClient",
    "RolloutConfig",
    "RolloutRecord",
    "RolloutStore",
    "RolloutWorker",
    "SafetensorsWeightPublisher",
    "SequenceBatch",
    "SequencePacker",
    "StepMetrics",
    "SyncController",
    "SyncStepResult",
    "decode_branch_extras",
    "merge_branch_segment",
]
