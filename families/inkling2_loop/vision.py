# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 Loop vision encoder (ViT + axial 2D RoPE + 2x2 patch merger) TensorRT builder."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Inkling2VisionConfig
from .trt_ops import TrtGraph, build_engine


def _rotate_pairwise(
    g: TrtGraph, x_fp32: trt.ITensor, num_heads: int, head_dim: int
) -> trt.ITensor:
    """Rotate each interleaved channel pair `(x0, x1)` -> `(-x1, x0)` on `(S, H, D)` FP32."""
    half = head_dim // 2
    pairs = g.reshape(x_fp32, (-1, num_heads, half, 2))
    s_dim = g.dim0_i64(x_fp32)
    size = g.concat([s_dim, g.const(np.array([num_heads, half, 1], dtype=np.int64))], axis=0)

    sl0 = g.n.add_slice(pairs, (0, 0, 0, 0), (1, num_heads, half, 1), (1, 1, 1, 1))
    sl0.set_input(2, size)
    x0 = sl0.get_output(0)

    sl1 = g.n.add_slice(pairs, (0, 0, 0, 1), (1, num_heads, half, 1), (1, 1, 1, 1))
    sl1.set_input(2, size)
    neg_x1 = g.unary(sl1.get_output(0), trt.UnaryOperation.NEG)

    rotated = g.concat([neg_x1, x0], axis=3)
    return g.reshape(rotated, (-1, num_heads, head_dim))


def _apply_vision_rope(
    g: TrtGraph,
    q: trt.ITensor,
    k: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    num_heads: int,
    head_dim: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Apply axial 2D pairwise RoPE in FP32 and cast back to input dtype."""
    target = q.dtype
    qf = g.cast(q, trt.float32)
    kf = g.cast(k, trt.float32)
    c = g.reshape(cos, (-1, 1, head_dim))
    s = g.reshape(sin, (-1, 1, head_dim))
    q_rot = g.add(g.mul(qf, c), g.mul(_rotate_pairwise(g, qf, num_heads, head_dim), s))
    k_rot = g.add(g.mul(kf, c), g.mul(_rotate_pairwise(g, kf, num_heads, head_dim), s))
    return g.cast(q_rot, target), g.cast(k_rot, target)


def load_vision_weights(
    checkpoint: SafetensorsCheckpoint, cfg: Inkling2VisionConfig
) -> dict[str, np.ndarray]:
    """Load and validate all Inkling 2 vision backbone and merger tensors."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    pf = cfg.patch_features
    pos_n = cfg.posemb_grid_size * cfg.posemb_grid_size
    merged_in = cfg.merge_unit * h
    proj_h = cfg.projection_hidden_dim
    out_h = cfg.text_hidden_size

    w: dict[str, np.ndarray] = {
        "class_embedding": checkpoint.bf16(
            "model.visual.backbone.embeddings.class_embedding", (h,)
        ),
        "cls_position_embedding": checkpoint.bf16(
            "model.visual.backbone.embeddings.cls_position_embedding", (h,)
        ),
        "patch_embedding": checkpoint.bf16(
            "model.visual.backbone.embeddings.patch_embedding.weight", (h, pf)
        ),
        "position_embedding": checkpoint.bf16(
            "model.visual.backbone.embeddings.position_embedding", (pos_n, h)
        ),
        "pre_ln_w": checkpoint.bf16("model.visual.backbone.ln_pre.weight", (h,)),
        "pre_ln_b": checkpoint.bf16("model.visual.backbone.ln_pre.bias", (h,)),
        "merger_fc1": checkpoint.bf16("model.visual.proj_in.weight", (proj_h, merged_in)),
        "merger_fc2": checkpoint.bf16("model.visual.proj_out.weight", (out_h, proj_h)),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.visual.backbone.layers.{i}"
        w[f"l{i}.ln1_w"] = checkpoint.bf16(f"{p}.ln_1.weight", (h,))
        w[f"l{i}.ln1_b"] = checkpoint.bf16(f"{p}.ln_1.bias", (h,))
        w[f"l{i}.ln2_w"] = checkpoint.bf16(f"{p}.ln_2.weight", (h,))
        w[f"l{i}.ln2_b"] = checkpoint.bf16(f"{p}.ln_2.bias", (h,))
        w[f"l{i}.ls1"] = checkpoint.bf16(f"{p}.ls_1.gamma", (h,))
        w[f"l{i}.ls2"] = checkpoint.bf16(f"{p}.ls_2.gamma", (h,))
        w[f"l{i}.q_w"] = checkpoint.bf16(f"{p}.self_attn.q_proj.weight", (h, h))
        w[f"l{i}.q_b"] = checkpoint.bf16(f"{p}.self_attn.q_proj.bias", (h,))
        w[f"l{i}.k_w"] = checkpoint.bf16(f"{p}.self_attn.k_proj.weight", (h, h))
        w[f"l{i}.k_b"] = checkpoint.bf16(f"{p}.self_attn.k_proj.bias", (h,))
        w[f"l{i}.v_w"] = checkpoint.bf16(f"{p}.self_attn.v_proj.weight", (h, h))
        w[f"l{i}.v_b"] = checkpoint.bf16(f"{p}.self_attn.v_proj.bias", (h,))
        w[f"l{i}.o_w"] = checkpoint.bf16(f"{p}.self_attn.out_proj.weight", (h, h))
        w[f"l{i}.o_b"] = checkpoint.bf16(f"{p}.self_attn.out_proj.bias", (h,))
        w[f"l{i}.fc1_w"] = checkpoint.bf16(f"{p}.mlp.c_fc.weight", (inter, h))
        w[f"l{i}.fc1_b"] = checkpoint.bf16(f"{p}.mlp.c_fc.bias", (inter,))
        w[f"l{i}.fc2_w"] = checkpoint.bf16(f"{p}.mlp.c_proj.weight", (h, inter))
        w[f"l{i}.fc2_b"] = checkpoint.bf16(f"{p}.mlp.c_proj.bias", (h,))
    return w


def _add_patch_pos_embedding(
    g: TrtGraph,
    patches: trt.ITensor,
    interp_indices: trt.ITensor,
    interp_weights: trt.ITensor,
    patch_embedding: np.ndarray,
    position_embedding: np.ndarray,
) -> trt.ITensor:
    """Project patches in FP32, add interpolated position embeddings in FP32, then cast once to BF16."""
    patch_emb = g.linear(patches, patch_embedding, out_dtype=trt.float32, fp32_accum=True)
    pos_table = g.const(position_embedding)
    gathered_pos = g.cast(g.gather(pos_table, interp_indices, axis=0), trt.float32)  # (N, 4, H)
    pos_emb = g.reduce(
        g.mul(gathered_pos, g.reshape(interp_weights, (-1, 4, 1))),
        trt.ReduceOperation.SUM,
        axis=1,
        keep_dims=False,
    )
    return g.cast(g.add(patch_emb, pos_emb), trt.bfloat16)


def build_vision_engine(
    cfg: Inkling2VisionConfig,
    weights: dict[str, np.ndarray],
    max_patches: int,
    *,
    verbose: bool = False,
) -> bytes:
    """Build `visual.plan` encoding one image of `N = M * merge^2` patches into `M` LLM vectors."""
    h = cfg.hidden_size
    heads = cfg.num_attention_heads
    hd = cfg.head_dim
    pf = cfg.patch_features
    merge_unit = cfg.merge_unit
    scale = 1.0 / math.sqrt(float(hd))

    def _define(g: TrtGraph) -> None:
        patches = g.input("patches", trt.bfloat16, (-1, pf))
        interp_indices = g.input("interp_indices", trt.int32, (-1, 4))
        interp_weights = g.input("interp_weights", trt.float32, (-1, 4))
        cos = g.input("cos", trt.float32, (-1, hd))
        sin = g.input("sin", trt.float32, (-1, hd))

        patch_emb = _add_patch_pos_embedding(
            g,
            patches,
            interp_indices,
            interp_weights,
            weights["patch_embedding"],
            weights["position_embedding"],
        )

        cls_vec = (
            weights["class_embedding"].astype(np.float32)
            + weights["cls_position_embedding"].astype(np.float32)
        ).astype(weights["class_embedding"].dtype)
        cls_tok = g.const(cls_vec.reshape(1, h))
        hidden = g.concat([cls_tok, patch_emb], axis=0)  # (N + 1, H)
        hidden = g.layer_norm(
            hidden,
            weights["pre_ln_w"],
            weights["pre_ln_b"],
            cfg.layer_norm_eps,
            out_dtype=trt.bfloat16,
        )

        scale_c = g.scalar(scale, trt.float32, 3)
        for i in range(cfg.num_hidden_layers):
            res = hidden
            ln1 = g.layer_norm(
                hidden,
                weights[f"l{i}.ln1_w"],
                weights[f"l{i}.ln1_b"],
                cfg.layer_norm_eps,
                out_dtype=trt.bfloat16,
            )
            q = g.reshape(
                g.linear(ln1, weights[f"l{i}.q_w"], weights[f"l{i}.q_b"], out_dtype=trt.bfloat16),
                (-1, heads, hd),
            )
            k = g.reshape(
                g.linear(ln1, weights[f"l{i}.k_w"], weights[f"l{i}.k_b"], out_dtype=trt.bfloat16),
                (-1, heads, hd),
            )
            v = g.reshape(
                g.linear(ln1, weights[f"l{i}.v_w"], weights[f"l{i}.v_b"], out_dtype=trt.bfloat16),
                (-1, heads, hd),
            )
            q, k = _apply_vision_rope(g, q, k, cos, sin, heads, hd)

            q_h = g.cast(g.permute(q, (1, 0, 2)), trt.float32)  # (heads, S, hd)
            k_h = g.cast(g.permute(k, (1, 0, 2)), trt.float32)
            v_h = g.cast(g.permute(v, (1, 0, 2)), trt.float32)
            scores = g.mul(g.matmul(q_h, k_h, op_b=trt.MatrixOperation.TRANSPOSE), scale_c)
            probs = g.softmax(scores, axis=2)
            attn_out = g.cast(g.matmul(probs, v_h), trt.bfloat16)  # (heads, S, hd)
            attn_out = g.reshape(g.permute(attn_out, (1, 0, 2)), (-1, h))
            attn_proj = g.linear(
                attn_out, weights[f"l{i}.o_w"], weights[f"l{i}.o_b"], out_dtype=trt.bfloat16
            )
            ls1 = g.const(weights[f"l{i}.ls1"].astype(np.float32).reshape(1, h))
            hidden = g.cast(
                g.add(g.cast(res, trt.float32), g.mul(ls1, g.cast(attn_proj, trt.float32))),
                trt.bfloat16,
            )

            res = hidden
            ln2 = g.layer_norm(
                hidden,
                weights[f"l{i}.ln2_w"],
                weights[f"l{i}.ln2_b"],
                cfg.layer_norm_eps,
                out_dtype=trt.bfloat16,
            )
            mlp = g.linear(
                ln2, weights[f"l{i}.fc1_w"], weights[f"l{i}.fc1_b"], out_dtype=trt.bfloat16
            )
            mlp = g.gelu_erf(mlp, out_dtype=trt.bfloat16)
            mlp = g.linear(
                mlp, weights[f"l{i}.fc2_w"], weights[f"l{i}.fc2_b"], out_dtype=trt.bfloat16
            )
            ls2 = g.const(weights[f"l{i}.ls2"].astype(np.float32).reshape(1, h))
            hidden = g.cast(
                g.add(g.cast(res, trt.float32), g.mul(ls2, g.cast(mlp, trt.float32))),
                trt.bfloat16,
            )

        # Drop prepended CLS token -> (N, H), group into (M, merge_unit * H), project to LLM hidden size.
        n_dim = g.dim0_i64(patches)
        patch_size = g.concat([n_dim, g.const(np.array([h], dtype=np.int64))], axis=0)
        sl = g.n.add_slice(hidden, (1, 0), (1, h), (1, 1))
        sl.set_input(2, patch_size)
        patch_states = sl.get_output(0)

        merged = g.reshape(patch_states, (-1, merge_unit * h))
        feat = g.linear(merged, weights["merger_fc1"], out_dtype=trt.bfloat16, fp32_accum=False)
        feat = g.gelu_erf(feat, out_dtype=trt.bfloat16)
        feat = g.linear(feat, weights["merger_fc2"], out_dtype=trt.bfloat16, fp32_accum=False)
        g.output(feat, "features")

    min_n = merge_unit
    opt_n = min(max_patches, max(min_n, 256 * merge_unit))
    variable_profile = {
        "patches": ((min_n, pf), (opt_n, pf), (max_patches, pf)),
        "interp_indices": ((min_n, 4), (opt_n, 4), (max_patches, 4)),
        "interp_weights": ((min_n, 4), (opt_n, 4), (max_patches, 4)),
        "cos": ((min_n + 1, hd), (opt_n + 1, hd), (max_patches + 1, hd)),
        "sin": ((min_n + 1, hd), (opt_n + 1, hd), (max_patches + 1, hd)),
    }
    min_tile_profile = {
        "patches": ((min_n, pf), (min_n, pf), (min_n, pf)),
        "interp_indices": ((min_n, 4), (min_n, 4), (min_n, 4)),
        "interp_weights": ((min_n, 4), (min_n, 4), (min_n, 4)),
        "cos": ((min_n + 1, hd), (min_n + 1, hd), (min_n + 1, hd)),
        "sin": ((min_n + 1, hd), (min_n + 1, hd), (min_n + 1, hd)),
    }
    return build_engine(_define, [variable_profile, min_tile_profile], verbose=verbose)
