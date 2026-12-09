# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-token AriaTextForCausalLM decoder network with top-k MoE and shared experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import Checkpoint
from .config import TextConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def rope_tables(length: int, config: TextConfig) -> tuple[np.ndarray, np.ndarray]:
    """Compute FP32 RoPE cos/sin tables of shape ``[length, head_dim]``."""
    dim = config.head_dim
    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = (np.float32(1.0) / np.power(np.float32(config.rope_theta), exponent)).astype(
        np.float32
    )
    if not np.all(np.isfinite(inv_freq)):
        raise ValueError("aria RoPE inverse frequencies are not finite")
    positions = np.arange(length, dtype=np.float32)[:, None]
    angles = positions * inv_freq[None, :]
    if not np.all(np.isfinite(angles)):
        raise ValueError(f"aria RoPE angles overflow float32 at capacity {length - 1}")
    emb = np.concatenate((angles, angles), axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


class _DecoderLayerWeights:
    def __init__(self, checkpoint: Checkpoint, config: TextConfig, index: int):
        prefix = f"language_model.model.layers.{index}"
        get = checkpoint.get
        h = config.hidden_size
        kv_w = config.kv_width
        e = config.moe_num_experts
        inter = config.intermediate_size
        shared_inter = config.shared_intermediate_size

        self.input_norm = get(f"{prefix}.input_layernorm.weight", (h,))
        self.post_norm = get(f"{prefix}.post_attention_layernorm.weight", (h,))
        self.q_proj = get(f"{prefix}.self_attn.q_proj.weight", (h, h))
        self.k_proj = get(f"{prefix}.self_attn.k_proj.weight", (kv_w, h))
        self.v_proj = get(f"{prefix}.self_attn.v_proj.weight", (kv_w, h))
        self.o_proj = get(f"{prefix}.self_attn.o_proj.weight", (h, h))
        self.router = get(f"{prefix}.mlp.router.weight", (e, h))
        self.experts_fc1 = get(f"{prefix}.mlp.experts.fc1.weight", (e, h, 2 * inter))
        self.experts_fc2 = get(f"{prefix}.mlp.experts.fc2.weight", (e, inter, h))
        self.shared_gate = get(f"{prefix}.mlp.shared_experts.gate_proj.weight", (shared_inter, h))
        self.shared_up = get(f"{prefix}.mlp.shared_experts.up_proj.weight", (shared_inter, h))
        self.shared_down = get(f"{prefix}.mlp.shared_experts.down_proj.weight", (h, shared_inter))


def load_decoder(checkpoint: Checkpoint, config: TextConfig) -> dict:
    """Load and shape-validate all language model weights from ``checkpoint``."""
    h, vocab = config.hidden_size, config.vocab_size
    return {
        "embedding": checkpoint.get("language_model.model.embed_tokens.weight", (vocab, h)),
        "layers": [_DecoderLayerWeights(checkpoint, config, i) for i in range(config.num_hidden_layers)],
        "final_norm": checkpoint.get("language_model.model.norm.weight", (h,)),
        "lm_head": checkpoint.get("language_model.lm_head.weight", (vocab, h)),
    }


def _apply_rope(
    g: Graph,
    tensor: trt.ITensor,
    heads: int,
    head_dim: int,
    cos_row: trt.ITensor,
    sin_row: trt.ITensor,
) -> trt.ITensor:
    """Apply rotary position embedding in FP32 and round once back to ``tensor.dtype``."""
    half = head_dim // 2
    x32 = g.f32(g.reshape(tensor, (heads, head_dim)))
    x1 = g.slice(x32, (0, 0), (heads, half))
    x2 = g.slice(x32, (0, half), (heads, half))
    rot = g.concat([g.unary(x2, g.trt.UnaryOperation.NEG), x1], axis=1)
    rotated = g.add(g.mul(x32, cos_row), g.mul(rot, sin_row))
    return g.cast(rotated, tensor.dtype)


def _attention(
    g: Graph,
    x: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    mask: trt.ITensor,
    cos_row: trt.ITensor,
    sin_row: trt.ITensor,
    layer: _DecoderLayerWeights,
    config: TextConfig,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    kv_width = config.kv_width
    groups = heads // kv_heads
    work = x.dtype

    q = _apply_rope(g, g.linear(x, layer.q_proj), heads, head_dim, cos_row, sin_row)
    k_rot = _apply_rope(g, g.linear(x, layer.k_proj), kv_heads, head_dim, cos_row, sin_row)
    present_k = g.reshape(k_rot, (1, kv_width))
    present_v = g.linear(x, layer.v_proj)

    keys = g.concat([cache_k, present_k], axis=0)
    values = g.concat([cache_v, present_v], axis=0)
    window = keys.shape[0]

    q5 = g.reshape(q, (1, kv_heads, groups, 1, head_dim))
    k5 = g.reshape(keys, (1, window, kv_heads, 1, head_dim), transpose=(0, 2, 3, 1, 4))
    v5 = g.reshape(values, (1, window, kv_heads, 1, head_dim), transpose=(0, 2, 3, 1, 4))
    mask5 = g.reshape(mask, (1, 1, 1, 1, window))

    context = g.attention(q5, k5, v5, head_dim**-0.5, mask5)
    context = g.cast(g.reshape(context, (1, config.hidden_size)), work)
    return g.linear(context, layer.o_proj), present_k, present_v


def _moe(g: Graph, x: trt.ITensor, layer: _DecoderLayerWeights, config: TextConfig) -> trt.ITensor:
    """Aria MoE: top-k router logits -> FP32 softmax -> SwiGLU routed experts + shared experts."""
    work = x.dtype
    top_k = config.moe_topk
    hidden = config.hidden_size
    inter = config.intermediate_size

    router_logits = g.f32(g.linear(x, layer.router))
    topk = g.network.add_topk(router_logits, g.trt.TopKOperation.MAX, top_k, 1 << 1)
    top_logits, top_indices = topk.get_output(0), topk.get_output(1)
    top_weights = g.softmax(top_logits, axis=1)

    flat_ids = g.reshape(top_indices, (top_k,))
    fc1 = g.gather(g.const(layer.experts_fc1), flat_ids, 0)
    fc2 = g.gather(g.const(layer.experts_fc2), flat_ids, 0)

    x_exp = g.reshape(x, (1, 1, hidden))
    fc1_out = g.matmul(x_exp, fc1, transpose_b=False)
    projection = g.slice(fc1_out, (0, 0, 0), (top_k, 1, inter))
    gate = g.slice(fc1_out, (0, 0, inter), (top_k, 1, inter))
    # Evaluate SiLU and the SwiGLU product in FP32, then run BF16/FP32 expert GEMMs and FP32 sum.
    activated = g.cast(g.mul(g.silu_f32(projection), g.f32(gate)), work)
    expert_out = g.matmul(activated, fc2, transpose_b=False)

    weighted = g.mul(
        g.f32(g.reshape(expert_out, (top_k, hidden))),
        g.reshape(top_weights, (top_k, 1)),
    )
    routed_f32 = g.reduce(weighted, g.trt.ReduceOperation.SUM, 0, keep=True)

    shared_gate = g.linear(x, layer.shared_gate)
    shared_up = g.linear(x, layer.shared_up)
    shared_act = g.cast(g.mul(g.silu_f32(shared_gate), g.f32(shared_up)), work)
    shared_out = g.linear(shared_act, layer.shared_down)

    return g.cast(g.add(routed_f32, g.f32(shared_out)), work)


def build_decoder_network(
    network: trt.INetworkDefinition,
    weights: dict,
    config: TextConfig,
    capacity: int,
    work: trt.DataType,
) -> Graph:
    """Build the single-token AriaTextForCausalLM network with explicit KV cache I/O."""
    g = Graph(network, work)
    trt = g.trt
    hidden = config.hidden_size
    kv_width = config.kv_width
    window = capacity + 1

    token_id = network.add_input("token_id", trt.int32, (1,))
    position_id = network.add_input("position_id", trt.int32, (1,))
    attention_mask = network.add_input("attention_mask", trt.float32, (1, window))
    visual_embedding = network.add_input("visual_embedding", trt.float32, (1, hidden))
    use_visual = network.add_input("use_visual_embedding", trt.int32, (1, 1))

    k_inputs = []
    v_inputs = []
    for i in range(config.num_hidden_layers):
        k_inputs.append(network.add_input(f"cache_k_{i}", work, (capacity, kv_width)))
        v_inputs.append(network.add_input(f"cache_v_{i}", work, (capacity, kv_width)))

    token_embed = g.gather(g.const(weights["embedding"]), token_id, 0)
    hidden_state = network.add_select(
        g.cast(use_visual, trt.bool),
        g.cast(visual_embedding, work),
        token_embed,
    ).get_output(0)

    cos_np, sin_np = rope_tables(window, config)
    cos_row = g.gather(g.const(cos_np, trt.float32), position_id, 0)
    sin_row = g.gather(g.const(sin_np, trt.float32), position_id, 0)

    kv_outputs: list[tuple[str, trt.ITensor]] = []
    for i, layer in enumerate(weights["layers"]):
        residual = hidden_state
        normed = g.rms_norm(hidden_state, layer.input_norm, config.rms_norm_eps)
        attn_out, present_k, present_v = _attention(
            g,
            normed,
            k_inputs[i],
            v_inputs[i],
            attention_mask,
            cos_row,
            sin_row,
            layer,
            config,
        )
        kv_outputs.append((f"present_k_{i}", present_k))
        kv_outputs.append((f"present_v_{i}", present_v))
        hidden_state = g.add(residual, attn_out)

        residual = hidden_state
        normed = g.rms_norm(hidden_state, layer.post_norm, config.rms_norm_eps)
        hidden_state = g.add(residual, _moe(g, normed, layer, config))

    final_hidden = g.rms_norm(hidden_state, weights["final_norm"], config.rms_norm_eps)
    # Run the LM-head projection in FP32 so BF16 rounding cannot collapse logit ranking before sampling.
    lm_head_f32 = g.const(weights["lm_head"], g.trt.float32)
    logits = g.matmul(g.f32(final_hidden), lm_head_f32, transpose_b=True)
    logits.name = "logits"
    network.mark_output(logits)

    for name, tensor in kv_outputs:
        tensor.name = name
        network.mark_output(tensor)

    return g
