"""Standalone differentiable model implementations inside SparRL (zero cross-repo imports)."""

from sparrl.models.qwen import QwenConfig, QwenForCausalLM, QwenModelAdapter

__all__ = ["QwenConfig", "QwenForCausalLM", "QwenModelAdapter"]
