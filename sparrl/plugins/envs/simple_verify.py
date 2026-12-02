"""Lightweight deterministic verification environment plugin for M2-1 closed-loop testing."""

from __future__ import annotations

from collections.abc import Callable

from sparrl.core.types import ProblemSpec
from sparrl.plugins.base import ENV_REGISTRY, EnvPlugin, PerRolloutGrader

RuleFn = Callable[[ProblemSpec, str, list[int]], float]


class SimpleVerifyGrader(PerRolloutGrader):
    """Deterministic rule-based grader supporting target-substring, token-set, or custom rules."""

    def __init__(self, custom_rule: RuleFn | None = None) -> None:
        self._custom_rule = custom_rule

    def grade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        if self._custom_rule is not None:
            return float(self._custom_rule(problem, response_text, response_token_ids))
        target = problem.metadata.get("target_substring")
        if target is not None:
            return 1.0 if str(target) in response_text else 0.0
        target_tokens = problem.metadata.get("target_token_ids")
        if target_tokens is not None:
            target_set = set(int(t) for t in target_tokens)
            return 1.0 if any(t in target_set for t in response_token_ids) else 0.0
        max_len = problem.metadata.get("min_length_threshold")
        if max_len is not None:
            return 1.0 if len(response_token_ids) >= int(max_len) else 0.0
        raise ValueError(
            f"Problem '{problem.problem_id}' lacks verification metadata "
            "(expected target_substring, target_token_ids, min_length_threshold, or custom_rule)"
        )


def make_simple_verify_env(
    name: str = "simple_verify",
    custom_rule: RuleFn | None = None,
) -> EnvPlugin:
    return EnvPlugin(
        name=name,
        per_rollout_grader=SimpleVerifyGrader(custom_rule=custom_rule),
    )


ENV_REGISTRY.register("simple_verify", make_simple_verify_env())
