"""Pluggable extension contracts and registries (Env, Algorithm, Model, RequestHook)."""

from sparrl.plugins import algos as _algos  # noqa: F401 - register built-in algorithm plugins
from sparrl.plugins import envs as _envs  # noqa: F401 - register built-in environment plugins
from sparrl.plugins.base import (
    ALGO_REGISTRY,
    ENV_REGISTRY,
    MODEL_REGISTRY,
    AdvantageEstimator,
    AlgorithmPlugin,
    DataRequirements,
    EnvAdapter,
    EnvPlugin,
    GroupGrader,
    ModelAdapter,
    PerRolloutGrader,
    PluginRegistry,
    PolicyLoss,
    RecordEnricher,
    RequestHook,
    StepResult,
)

__all__ = [
    "ALGO_REGISTRY",
    "ENV_REGISTRY",
    "MODEL_REGISTRY",
    "AdvantageEstimator",
    "AlgorithmPlugin",
    "DataRequirements",
    "EnvAdapter",
    "EnvPlugin",
    "GroupGrader",
    "ModelAdapter",
    "PerRolloutGrader",
    "PluginRegistry",
    "PolicyLoss",
    "RecordEnricher",
    "RequestHook",
    "StepResult",
]
