# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLIP text encoder + text_projection TensorRT graph for OmDet-Turbo."""

from __future__ import annotations

import numpy as np

from .graph import Graph

TEXT_PREFIX = "language_backbone.model.text_model"
CAUSAL_MASK_FILL = -1.0e9


def build_text_encoder(g: Graph, input_ids, eos_flat_indices, weights: dict[str, np.ndarray], cfg: dict):
    """Build CLIPTextModel + EOS-pooled text_projection.

    Inputs:
        input_ids: INT32 [B, seq_len] (dynamic B)
        eos_flat_indices: INT32 [B] (flat index b * seq_len + eos_pos[b])
    Returns:
        (last_hidden_state [B, seq_len, H], class_embeddings [B, out_dim])
    """
    text_cfg = cfg["text"]
    vocab_size = text_cfg["vocab_size"]
    hidden_size = text_cfg["hidden_size"]
    num_layers = text_cfg["num_hidden_layers"]
    num_heads = text_cfg["num_attention_heads"]
    head_dim = hidden_size // num_heads
    seq_len = text_cfg["max_position_embeddings"]
    eps = text_cfg["layer_norm_eps"]

    tok_table = g.constant(weights[f"{TEXT_PREFIX}.embeddings.token_embedding.weight"], (vocab_size, hidden_size))
    tok_emb = g.network.add_gather(tok_table, input_ids, axis=0).get_output(0)
    pos_emb = g.constant(weights[f"{TEXT_PREFIX}.embeddings.position_embedding.weight"][:seq_len], (1, seq_len, hidden_size))
    hidden = g.add(tok_emb, pos_emb)

    causal_np = np.triu(np.full((seq_len, seq_len), CAUSAL_MASK_FILL, dtype=np.float32), k=1)
    causal_mask = g.constant(causal_np, (1, 1, seq_len, seq_len))

    for idx in range(num_layers):
        lp = f"{TEXT_PREFIX}.encoder.layers.{idx}"
        normed = g.layer_norm(hidden, weights[f"{lp}.layer_norm1.weight"], weights[f"{lp}.layer_norm1.bias"], eps)
        q = g.linear(normed, weights[f"{lp}.self_attn.q_proj.weight"], weights[f"{lp}.self_attn.q_proj.bias"])
        k = g.linear(normed, weights[f"{lp}.self_attn.k_proj.weight"], weights[f"{lp}.self_attn.k_proj.bias"])
        v = g.linear(normed, weights[f"{lp}.self_attn.v_proj.weight"], weights[f"{lp}.self_attn.v_proj.bias"])

        # Use 0 in reshape_dims so TensorRT preserves dynamic batch dimension 0.
        q_s = g.shuffle(q, reshape=(0, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        k_s = g.shuffle(k, reshape=(0, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        v_s = g.shuffle(v, reshape=(0, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        scores = g.matmul(q_s, k_s, transpose_b=True)
        scores = g.mul(scores, g.scalar(float(head_dim**-0.5), 4))
        scores = g.add(scores, causal_mask)
        probs = g.softmax(scores, axis=3)
        ctx = g.matmul(probs, v_s, transpose_b=False)
        merged = g.shuffle(ctx, first=(0, 2, 1, 3), reshape=(0, seq_len, hidden_size))
        attn_out = g.linear(
            merged, weights[f"{lp}.self_attn.out_proj.weight"], weights[f"{lp}.self_attn.out_proj.bias"]
        )
        hidden = g.add(hidden, attn_out)

        normed = g.layer_norm(hidden, weights[f"{lp}.layer_norm2.weight"], weights[f"{lp}.layer_norm2.bias"], eps)
        ffn = g.linear(normed, weights[f"{lp}.mlp.fc1.weight"], weights[f"{lp}.mlp.fc1.bias"])
        ffn = g.quick_gelu(ffn)
        ffn = g.linear(ffn, weights[f"{lp}.mlp.fc2.weight"], weights[f"{lp}.mlp.fc2.bias"])
        hidden = g.add(hidden, ffn)

    last_hidden = g.layer_norm(
        hidden,
        weights[f"{TEXT_PREFIX}.final_layer_norm.weight"],
        weights[f"{TEXT_PREFIX}.final_layer_norm.bias"],
        eps,
    )

    flat_hidden = g.shuffle(last_hidden, reshape=(-1, hidden_size))
    pooled = g.network.add_gather(flat_hidden, eos_flat_indices, axis=0).get_output(0)
    # language_backbone.text_projection is stored as [in_dim, out_dim] and right-multiplied without transpose.
    class_emb = g.linear(pooled, weights["language_backbone.text_projection"], bias=None, transpose=False)
    return last_hidden, class_emb
