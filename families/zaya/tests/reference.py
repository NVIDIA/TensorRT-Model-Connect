# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PyTorch full-prefix FP32 reference for ZayaForCausalLM checkpoints.

Adapted from the mathematical specification of ZayaForCausalLM in Hugging Face
Transformers (commit 431e9e9df58ce80fcc7b83b112dcf42b3dcb6d5f, Copyright 2026
Zyphra and the HuggingFace Inc. team, Apache-2.0), including the partial RoPE
helper adapted from Transformers GLM (Copyright 2024 The GLM & ZhipuAI team and
the HuggingFace Inc. team, Apache-2.0; see families/zaya/NOTICE).
"""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from ..checkpoint import expected_tensors
from ..config import HYBRID_SLIDING, ZayaConfig, parse_config, read_object


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    if rotary_dim < q.shape[-1]:
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class ZayaReference:
    def __init__(self, directory: Path, device: str | torch.device):
        raw = read_object(directory / "config.json")
        self.cfg: ZayaConfig = parse_config(raw)
        self.device = torch.device(device)
        expected = expected_tensors(self.cfg)
        self.weights = {}
        index = directory / "model.safetensors.index.json"
        if index.exists():
            weight_map = read_object(index).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("shard index requires a nonempty weight_map")
            by_shard: dict[str, set[str]] = {}
            for tensor_name, shard_name in weight_map.items():
                if (
                    not isinstance(tensor_name, str)
                    or not isinstance(shard_name, str)
                    or Path(shard_name).name != shard_name
                    or not shard_name.endswith(".safetensors")
                ):
                    raise ValueError(f"invalid safetensors shard entry {shard_name!r}")
                by_shard.setdefault(shard_name, set()).add(tensor_name)
            shard_items = list(by_shard.items())
        else:
            shard_items = [("model.safetensors", None)]
        for shard_name, declared in shard_items:
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise ValueError(f"missing safetensors shard {shard_name}")
            reader = safe_open(shard_path, framework="pt")
            keys = set(reader.keys())
            if declared is not None and keys != declared:
                raise ValueError(f"tensor keys in {shard_name} differ from shard index")
            for name in keys:
                if name in self.weights or name not in expected:
                    raise ValueError(f"unexpected or repeated checkpoint tensor {name}")
                meta = reader.get_slice(name)
                if meta.get_dtype() != "BF16" or tuple(meta.get_shape()) != expected[name]:
                    raise ValueError(f"{name} must be BF16 with shape {expected[name]}")
                self.weights[name] = reader
        if self.weights.keys() != expected.keys():
            raise ValueError("checkpoint is missing expected tensors")
        self.embedding = self.weight("model.embed_tokens.weight")

    def weight(self, name: str) -> torch.Tensor:
        return self.weights[name].get_tensor(name).to(device=self.device, dtype=torch.float32)

    def linear(self, x: torch.Tensor, name: str, *, bias: bool = False) -> torch.Tensor:
        b = self.weight(f"{name}.bias") if bias else None
        return F.linear(x, self.weight(f"{name}.weight"), b)

    def rms_norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.cfg.rms_norm_eps) * self.weight(f"{name}.weight")

    def residual_scale(
        self, hidden: torch.Tensor, residual: torch.Tensor, name: str
    ) -> torch.Tensor:
        h = (hidden + self.weight(f"{name}.hidden_states_bias")) * self.weight(
            f"{name}.hidden_states_scale"
        )
        r = (residual + self.weight(f"{name}.residual_bias")) * self.weight(
            f"{name}.residual_scale"
        )
        return h + r

    def rope_cos_sin(self, seq_len: int, layer_type: str) -> tuple[torch.Tensor, torch.Tensor]:
        rope_cfg = self.cfg.rope_by_layer_type[layer_type]
        dim = rope_cfg.rotary_dim
        inv_freq = 1.0 / (
            rope_cfg.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=self.device) / dim)
        )
        positions = torch.arange(seq_len, dtype=torch.float32, device=self.device)
        freqs = positions[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    def cca_projection(
        self, x: torch.Tensor, prefix: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [1, T, hidden]
        cfg = self.cfg
        seq_len = x.shape[1]
        proj = f"{prefix}.qkv_proj"
        q_proj = self.linear(x, f"{proj}.q_proj")
        k_proj = self.linear(x, f"{proj}.k_proj")
        qk_states = torch.cat([q_proj, k_proj], dim=-1)

        q_res = q_proj.view(1, seq_len, cfg.num_attention_heads, cfg.head_dim)
        k_res = k_proj.view(1, seq_len, cfg.num_key_value_heads, cfg.head_dim).repeat_interleave(
            cfg.num_key_value_groups, dim=2
        )
        q_res = (q_res + k_res) * 0.5
        k_res = q_res.view(
            1, seq_len, cfg.num_key_value_heads, cfg.num_key_value_groups, cfg.head_dim
        ).mean(dim=3)

        qk_t = qk_states.transpose(1, 2)
        if cfg.conv_kernel_size > 0:
            qk_t = F.pad(qk_t, (cfg.conv_kernel_size, 0))
        qk_t = F.conv1d(
            qk_t,
            self.weight(f"{proj}.conv_qk_depthwise.weight"),
            self.weight(f"{proj}.conv_qk_depthwise.bias"),
            groups=cfg.conv_channels,
        )
        qk_t = F.conv1d(
            qk_t,
            self.weight(f"{proj}.conv_qk_grouped.weight"),
            self.weight(f"{proj}.conv_qk_grouped.bias"),
            groups=cfg.num_attention_heads + cfg.num_key_value_heads,
        ).transpose(1, 2)

        q = (
            qk_t[..., : cfg.attention_width].view(1, seq_len, cfg.num_attention_heads, cfg.head_dim)
            + q_res
        )
        k = (
            qk_t[..., cfg.attention_width :].view(1, seq_len, cfg.num_key_value_heads, cfg.head_dim)
            + k_res
        )

        v_cur = self.linear(x, f"{proj}.v_proj_current")
        v_del_raw = self.linear(x, f"{proj}.v_proj_delayed")
        zero_init = torch.zeros((1, 1, cfg.kv_width // 2), dtype=torch.float32, device=self.device)
        v_del = torch.cat([zero_init, v_del_raw[:, :-1, :]], dim=1)
        v = torch.cat([v_cur, v_del], dim=-1).view(
            1, seq_len, cfg.num_key_value_heads, cfg.head_dim
        )
        return q, k, v

    def attention(
        self,
        x: torch.Tensor,
        prefix: str,
        layer_idx: int,
        cos_sin_by_type: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        cfg = self.cfg
        seq_len = x.shape[1]
        layer_type = cfg.layer_types[layer_idx]
        q, k, v = self.cca_projection(x, prefix)

        norm_eps = torch.finfo(torch.float32).eps
        scale = math.sqrt(cfg.head_dim)
        q = q * (scale / q.norm(p=2, dim=-1, keepdim=True).clamp_min(norm_eps))
        k = k * (scale / k.norm(p=2, dim=-1, keepdim=True).clamp_min(norm_eps))
        k = k * self.weight(f"{prefix}.qk_norm.temp")[None, None, :, None]

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = cos_sin_by_type[layer_type]
        q, k = _apply_partial_rope(q, k, cos, sin)

        k_rep = k.repeat_interleave(cfg.num_key_value_groups, dim=1)
        v_rep = v.repeat_interleave(cfg.num_key_value_groups, dim=1)

        positions = torch.arange(seq_len, device=self.device)
        distance = positions[:, None] - positions[None, :]
        allowed = distance >= 0
        if layer_type == HYBRID_SLIDING:
            allowed = allowed & (distance < cfg.sliding_window)

        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (cfg.head_dim**-0.5)
        scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, seq_len, cfg.attention_width)
        return self.linear(out, f"{prefix}.o_proj")

    def moe(
        self, x: torch.Tensor, prefix: str, layer_idx: int, prev_router_h: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        gate = f"{prefix}.gate"
        router_h = self.linear(x, f"{gate}.down_proj", bias=True)
        if layer_idx > 0 and prev_router_h is not None:
            router_h = router_h + prev_router_h * self.weight(f"{gate}.router_states_scale")
        router_h_next = router_h.clone()

        r = self.rms_norm(router_h, f"{gate}.router_mlp.norm")
        r = F.gelu(self.linear(r, f"{gate}.router_mlp.fc1", bias=True))
        r = F.gelu(self.linear(r, f"{gate}.router_mlp.fc2", bias=True))
        router_logits = self.linear(r, f"{gate}.router_mlp.out_proj")
        router_probs = F.softmax(router_logits, dim=-1)

        biased = router_probs + self.weight(f"{gate}.balancing_biases")
        _, top_idx = torch.topk(biased, 1, dim=-1)
        top_prob = torch.gather(router_probs, dim=-1, index=top_idx)

        is_skip = top_idx == cfg.num_experts
        top_prob = top_prob.masked_fill(is_skip, 0.0)
        top_idx = top_idx.masked_fill(is_skip, 0)

        seq_len = x.shape[1]
        x_flat = x.reshape(seq_len, cfg.hidden_size)
        idx_flat = top_idx.reshape(seq_len)
        prob_flat = top_prob.reshape(seq_len, 1)
        skip_flat = is_skip.reshape(seq_len)

        gate_up_all = self.weight(f"{prefix}.experts.gate_up_proj")
        down_all = self.weight(f"{prefix}.experts.down_proj")
        out = torch.zeros_like(x_flat)
        for token_pos in range(seq_len):
            if bool(skip_flat[token_pos]):
                continue
            e = int(idx_flat[token_pos])
            proj = F.linear(x_flat[token_pos : token_pos + 1], gate_up_all[e])
            g_part, u_part = proj.chunk(2, dim=-1)
            e_out = F.linear(F.silu(g_part) * u_part, down_all[e])
            out[token_pos : token_pos + 1] = e_out * prob_flat[token_pos : token_pos + 1]
        return out.reshape(1, seq_len, cfg.hidden_size), router_h_next

    @torch.inference_mode()
    def forward_logits(self, token_ids: list[int]) -> torch.Tensor:
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        seq_len = ids.shape[1]
        cos_sin = {lt: self.rope_cos_sin(seq_len, lt) for lt in sorted(set(self.cfg.layer_types))}
        emb = self.embedding[ids]
        residual = (emb + self.weight("model.input_hidden_states_bias")) * self.weight(
            "model.input_hidden_states_scale"
        )
        prev_router_h: torch.Tensor | None = None
        for idx in range(self.cfg.num_hidden_layers):
            prefix = f"model.layers.{idx}"
            h = self.rms_norm(residual, f"{prefix}.input_layernorm")
            attn_out = self.attention(h, f"{prefix}.self_attn", idx, cos_sin)
            residual = self.residual_scale(
                attn_out, residual, f"{prefix}.post_attention_residual_scale"
            )
            h_mlp = self.rms_norm(residual, f"{prefix}.post_attention_layernorm")
            mlp_out, prev_router_h = self.moe(h_mlp, f"{prefix}.mlp", idx, prev_router_h)
            residual = self.residual_scale(mlp_out, residual, f"{prefix}.post_mlp_residual_scale")
        normed = self.rms_norm(residual, "model.norm")
        return F.linear(normed, self.embedding)[0]

    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], max_new_tokens: int, vocab_limit: int) -> list[int]:
        tokens = list(prompt_ids)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            all_logits = self.forward_logits(tokens)
            if all_logits.shape != (len(tokens), self.cfg.vocab_size):
                raise ValueError(f"unexpected reference logits shape {tuple(all_logits.shape)}")
            if not 1 <= vocab_limit <= all_logits.shape[1]:
                raise ValueError(f"vocab_limit {vocab_limit} exceeds model vocab size")
            if not torch.isfinite(all_logits[-1]).all():
                raise ValueError("nonfinite reference logits")
            logits = all_logits[-1, :vocab_limit]
            next_id = int(torch.argmax(logits).item())
            generated.append(next_id)
            if next_id == self.cfg.eos_token_id:
                break
            tokens.append(next_id)
        return generated
