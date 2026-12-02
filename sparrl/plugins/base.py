"""Core plugin interfaces decoupling environments, algorithms, models, and hooks from SparRL core."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
import torch
from torch import nn

from sparrl.core.types import LossOutput, ProblemSpec, RolloutRecord, SequenceBatch

T = TypeVar("T")


class PluginRegistry(Generic[T]):
    """Minimal name-keyed registry for pluggable extensions."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T, *, overwrite: bool = False) -> T:
        if not overwrite and name in self._items:
            raise ValueError(f"{self.kind} plugin '{name}' is already registered")
        self._items[name] = item
        return item

    def get(self, name: str) -> T:
        if name not in self._items:
            raise KeyError(
                f"Unknown {self.kind} plugin '{name}'. Available: {sorted(self._items)}"
            )
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items.keys())


@dataclass(frozen=True)
class DataRequirements:
    """Declarative rollout/data contract advertised by an AlgorithmPlugin."""

    requires_online_rollout: bool = True
    require_sampling_logprobs: bool = True
    require_model_logprobs: bool = False
    return_top_logprobs: int = 0
    required_rollout_extras: tuple[str, ...] = ()
    required_train_extras: tuple[str, ...] = ()
    require_unfiltered_sampling: bool = False


class RecordEnricher(ABC):
    """Optional async post-rollout hook that populates train-time record extras."""

    @abstractmethod
    async def enrich(self, records: list[RolloutRecord]) -> None:
        """Mutate records in place to add train-time extras before advantage computation."""


class AdvantageEstimator(ABC):
    """Computes per-rollout scalar or per-token advantages for one group of records."""

    @abstractmethod
    def compute(self, records: list[RolloutRecord]) -> list[float | np.ndarray]:
        """Return one advantage (scalar or float32 [R] array) per input record."""


class PolicyLoss(ABC):
    """Computes differentiable training loss from active-token FP32 logits and SequenceBatch."""

    @abstractmethod
    def compute(self, logits: torch.Tensor, batch: SequenceBatch) -> LossOutput:
        """Return scalar loss tensor and detached diagnostic metrics."""


@dataclass(frozen=True)
class AlgorithmPlugin:
    """Orthogonal algorithm bundle: data requirements + enricher + advantage + policy loss."""

    name: str
    data_requirements: DataRequirements
    advantage_estimator: AdvantageEstimator
    policy_loss: PolicyLoss
    record_enricher: RecordEnricher | None = None


@dataclass
class StepResult:
    """Observation returned by one EnvAdapter.step() interaction."""

    observation: str
    done: bool
    reward_info: dict[str, Any] = field(default_factory=dict)


class EnvAdapter(ABC):
    """Generic async task environment interface (reset / step / close)."""

    @abstractmethod
    async def reset(self, problem: ProblemSpec) -> Any:
        """Initialize environment state for one rollout."""

    @abstractmethod
    async def step(self, state: Any, action_text: str) -> StepResult:
        """Execute one environment action and return observation + terminal flag."""

    @abstractmethod
    async def close(self, state: Any) -> None:
        """Clean up any external resources associated with state."""


class PerRolloutGrader(ABC):
    """Evaluates a single completed trajectory and returns a scalar reward."""

    @abstractmethod
    def grade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        """Score one trajectory."""

    async def agrade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        """Async wrapper offloading potentially blocking grade() off the event loop."""
        return float(
            await asyncio.to_thread(
                self.grade, problem, response_text, response_token_ids
            )
        )


class GroupGrader(ABC):
    """Optional group-level grader that may adjust rewards across all rollouts of a problem."""

    @abstractmethod
    def grade_group(
        self, problem: ProblemSpec, records: list[RolloutRecord]
    ) -> list[float]:
        """Return adjusted scalar rewards for the group."""


@dataclass(frozen=True)
class EnvPlugin:
    """Pluggable task environment + graders."""

    name: str
    per_rollout_grader: PerRolloutGrader
    env_adapter: EnvAdapter | None = None
    group_grader: GroupGrader | None = None


class ModelAdapter(ABC):
    """Trainable model interface decoupling Learner from concrete architectures and backends."""

    @abstractmethod
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute hidden states [T_total, H] across packed unpadded sequences."""

    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project active hidden states [T_active, H] into FP32 logits [T_active, V]."""

    @abstractmethod
    def export_safetensors(self, output_path: Path) -> Path:
        """Atomically export current weights to a standard safetensors file."""

    def load_safetensors(self, input_path: Path) -> None:
        """Load weights from a safetensors file or directory into this model adapter."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement load_safetensors()"
        )

    @abstractmethod
    def parameters(self) -> Iterable[nn.Parameter]:
        """Yield trainable parameters for optimization."""

    @abstractmethod
    def train(self, mode: bool = True) -> Any:
        """Set model train/eval mode."""


RequestHook = Callable[[ProblemSpec, dict[str, Any]], dict[str, Any]]

ENV_REGISTRY: PluginRegistry[EnvPlugin] = PluginRegistry("env")
ALGO_REGISTRY: PluginRegistry[AlgorithmPlugin] = PluginRegistry("algorithm")
MODEL_REGISTRY: PluginRegistry[type[ModelAdapter]] = PluginRegistry("model")
