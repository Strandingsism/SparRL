"""Standalone differentiable Qwen2/Qwen3 model and ModelAdapter for SparRL training."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
import json
import math
import os
from pathlib import Path
from typing import Any

from safetensors.torch import save_file as safetensors_save_file
import torch
from torch import nn
import torch.nn.functional as F

from sparrl.models.layers import RMSNorm, RotaryEmbedding, iter_safetensors_dir
from sparrl.plugins.base import MODEL_REGISTRY, ModelAdapter


@dataclass
class QwenConfig:
    """Configuration for standard Dense Qwen2/Qwen3 models."""

    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    qk_norm: bool = True
    sliding_window: int | None = None
    model_type: str = "qwen3"

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, **overrides: Any) -> QwenConfig:
        path = Path(model_dir)
        cfg_path = path / "config.json" if path.is_dir() else path
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        model_type = str(raw.get("model_type", "qwen3")).lower()
        if "qk_norm" not in raw:
            raw["qk_norm"] = model_type == "qwen3"
        if "attention_bias" not in raw:
            raw["attention_bias"] = model_type == "qwen2"
        if not raw.get("use_sliding_window", True):
            raw["sliding_window"] = None
        if "rope_parameters" in raw and isinstance(raw["rope_parameters"], dict):
            rp = raw["rope_parameters"]
            if "rope_theta" in rp:
                raw["rope_theta"] = rp["rope_theta"]

        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known}
        kwargs.update(overrides)
        return cls(**kwargs)


class QwenAttention(nn.Module):
    """Differentiable packed-sequence GQA attention (zero KV-cache inference coupling)."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        assert config.head_dim is not None
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qk_norm = config.qk_norm

        self.qkv_proj = nn.Linear(
            self.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False)
        if self.qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            partial_rotary_factor=1.0,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # [T_total, H]
        position_ids: torch.Tensor,  # [T_total]
        cu_seqlens_list: list[int],
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            assert self.q_norm is not None and self.k_norm is not None
            q = self.q_norm(q)  # type: ignore[assignment]
            k = self.k_norm(k)  # type: ignore[assignment]

        q, k = self.rotary_emb(position_ids, q, k)

        # Block-diagonal packed causal attention across cu_seqlens segments.
        outs: list[torch.Tensor] = []
        for s_idx in range(len(cu_seqlens_list) - 1):
            start = cu_seqlens_list[s_idx]
            end = cu_seqlens_list[s_idx + 1]
            # [1, H, S, D]
            qs = q[start:end].transpose(0, 1).unsqueeze(0)
            ks = k[start:end].transpose(0, 1).unsqueeze(0)
            vs = v[start:end].transpose(0, 1).unsqueeze(0)
            os_ = F.scaled_dot_product_attention(
                qs,
                ks,
                vs,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=True,
                scale=self.scale,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
            outs.append(os_.squeeze(0).transpose(0, 1).reshape(end - start, self.q_size))

        out = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        return self.o_proj(out)


class QwenMLP(nn.Module):
    """Differentiable SwiGLU MLP with packed gate_up_proj."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.ffn = config.intermediate_size
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * self.ffn, bias=False)
        self.down_proj = nn.Linear(self.ffn, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        g, u = gate_up.chunk(2, dim=-1)
        act = (F.silu(g.float()) * u.float()).to(gate_up.dtype)
        return self.down_proj(act)


class QwenDecoderLayer(nn.Module):
    """Pre-norm decoder block matching Qwen2/Qwen3 parameter naming."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.self_attn = QwenAttention(config)
        self.mlp = QwenMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        position_ids: torch.Tensor,
        cu_seqlens_list: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)  # type: ignore[assignment]
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)  # type: ignore[misc]
        hidden_states = self.self_attn(hidden_states, position_ids, cu_seqlens_list)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # type: ignore[misc]
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class QwenModel(nn.Module):
    """Backbone matching HF Qwen2/Qwen3 parameter hierarchy."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [QwenDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class QwenForCausalLM(nn.Module):
    """Standalone differentiable Qwen2/Qwen3 causal LM for SparRL training."""

    def __init__(self, config: QwenConfig) -> None:
        super().__init__()
        self.config = config
        self.model = QwenModel(config)
        self.lm_head: nn.Linear | None = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        cu_list = cu_seqlens.detach().cpu().tolist()
        h = self.model.embed_tokens(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.model.layers:
            h, residual = layer(h, residual, position_ids, cu_list)
        assert residual is not None
        h, _ = self.model.norm(h, residual)  # type: ignore[misc]
        return h

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.model.embed_tokens.weight).float()
        return self.lm_head(hidden_states).float()

    @torch.no_grad()
    def load_hf_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        require_complete: bool = True,
    ) -> set[str]:
        """Load standard HF sharded or packed safetensors weights into parameters."""
        c = self.config
        assert c.head_dim is not None
        q_size = c.num_attention_heads * c.head_dim
        kv_size = c.num_key_value_heads * c.head_dim
        ffn_size = c.intermediate_size

        shard_specs = (
            ("qkv_proj", "q_proj", 0, q_size),
            ("qkv_proj", "k_proj", q_size, kv_size),
            ("qkv_proj", "v_proj", q_size + kv_size, kv_size),
            ("gate_up_proj", "gate_proj", 0, ffn_size),
            ("gate_up_proj", "up_proj", ffn_size, ffn_size),
        )
        req_shards = {
            "qkv_proj": {"q_proj", "k_proj", "v_proj"},
            "gate_up_proj": {"gate_proj", "up_proj"},
        }

        params = dict(self.named_parameters())
        covered_full: set[str] = set()
        covered_shards: dict[str, tuple[str, set[str]]] = {}

        for name, weight in weights:
            if c.tie_word_embeddings and name == "lm_head.weight":
                continue

            matched = False
            for target_mod, shard_name, row_start, row_len in shard_specs:
                marker = f".{shard_name}."
                if marker not in name:
                    continue
                target_name = name.replace(marker, f".{target_mod}.")
                param = params[target_name]
                src = weight.to(device=param.device, dtype=param.dtype)
                param.data[row_start : row_start + row_len].copy_(src)
                _, seen = covered_shards.setdefault(target_name, (target_mod, set()))
                seen.add(shard_name)
                matched = True
                break
            if matched:
                continue

            if name not in params:
                raise ValueError(f"Unknown Qwen weight parameter '{name}'")
            param = params[name]
            param.data.copy_(weight.to(device=param.device, dtype=param.dtype))
            covered_full.add(name)

        for target_name, (target_mod, seen) in covered_shards.items():
            missing_s = req_shards[target_mod] - seen
            if missing_s:
                raise ValueError(f"Incomplete shards for '{target_name}': {sorted(missing_s)}")

        loaded = covered_full | set(covered_shards.keys())
        if require_complete:
            missing = set(params.keys()) - loaded
            if missing:
                raise ValueError(
                    f"Incomplete Qwen weights: missing {len(missing)} params (e.g. {sorted(missing)[:3]})"
                )
        return loaded

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        **config_overrides: Any,
    ) -> QwenForCausalLM:
        """Instantiate directly on target device/dtype without intermediate FP32 VRAM spill."""
        config = QwenConfig.from_pretrained(model_dir, **config_overrides)
        target_device = torch.device(device)
        with torch.device("meta"):
            model = cls(config=config)
        model = model.to(dtype=dtype)
        model = model.to_empty(device=target_device)
        model.load_hf_weights(iter_safetensors_dir(model_dir), require_complete=True)
        return model

    @torch.no_grad()
    def export_hf_state_dict(self) -> dict[str, torch.Tensor]:
        """Export parameters in standard HF unstacked naming on CPU."""
        c = self.config
        assert c.head_dim is not None
        q_size = c.num_attention_heads * c.head_dim
        kv_size = c.num_key_value_heads * c.head_dim
        ffn_size = c.intermediate_size

        out: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            t = param.detach().cpu().contiguous()
            if ".qkv_proj." in name:
                out[name.replace(".qkv_proj.", ".q_proj.")] = t[:q_size].contiguous()
                out[name.replace(".qkv_proj.", ".k_proj.")] = t[
                    q_size : q_size + kv_size
                ].contiguous()
                out[name.replace(".qkv_proj.", ".v_proj.")] = t[
                    q_size + kv_size :
                ].contiguous()
            elif ".gate_up_proj." in name:
                out[name.replace(".gate_up_proj.", ".gate_proj.")] = t[:ffn_size].contiguous()
                out[name.replace(".gate_up_proj.", ".up_proj.")] = t[ffn_size:].contiguous()
            else:
                out[name] = t
        return out


class QwenModelAdapter(ModelAdapter):
    """ModelAdapter wrapping standalone QwenForCausalLM with atomic safetensors export."""

    def __init__(self, model: QwenForCausalLM) -> None:
        self.model = model

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        **config_overrides: Any,
    ) -> QwenModelAdapter:
        model = QwenForCausalLM.from_pretrained(
            model_dir=model_dir,
            device=device,
            dtype=dtype,
            **config_overrides,
        )
        return cls(model=model)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.forward_hidden(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def export_safetensors(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        state = self.model.export_hf_state_dict()
        safetensors_save_file(state, str(tmp_path))
        os.replace(tmp_path, output_path)
        return output_path

    def load_safetensors(self, input_path: Path) -> None:
        self.model.load_hf_weights(
            iter_safetensors_dir(Path(input_path)), require_complete=True
        )

    def parameters(self) -> Iterable[nn.Parameter]:
        return self.model.parameters()

    def train(self, mode: bool = True) -> QwenForCausalLM:
        return self.model.train(mode)


MODEL_REGISTRY.register("qwen", QwenModelAdapter)
