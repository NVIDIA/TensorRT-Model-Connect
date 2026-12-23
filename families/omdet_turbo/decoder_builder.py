# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deformable transformer decoder, task encoder, and class/box heads for OmDet-Turbo."""

from __future__ import annotations

import numpy as np

from .graph import COSINE_LOGIT_SCALE, Graph, build_anchors, fold_batch_norm


def _mlp(g: Graph, x, weights: dict[str, np.ndarray], prefix: str, num_layers: int):
    for idx in range(num_layers):
        x = g.linear(x, weights[f"{prefix}.layers.{idx}.weight"], weights[f"{prefix}.layers.{idx}.bias"])
        if idx < num_layers - 1:
            x = g.relu(x)
    return x


def _class_similarity(g: Graph, query_feat, class_proj, distance_type: str):
    if distance_type == "cosine":
        return g.cosine_similarity_scaled(query_feat, class_proj, scale=COSINE_LOGIT_SCALE)
    if distance_type == "dot":
        return g.matmul(query_feat, class_proj, transpose_b=True)
    raise ValueError(f"Unsupported class_distance_type: {distance_type!r}")


def _deformable_cross_attention(
    g: Graph,
    posed_queries,
    vision_memory,
    reference_points,
    weights: dict[str, np.ndarray],
    prefix: str,
    shapes: list[tuple[int, int]],
    *,
    num_queries: int,
    num_heads: int,
    num_points: int,
    d_model: int,
):
    import tensorrt as trt

    num_levels = len(shapes)
    head_dim = d_model // num_heads

    value = g.linear(vision_memory, weights[f"{prefix}.value_proj.weight"], weights[f"{prefix}.value_proj.bias"])
    offsets = g.linear(
        posed_queries, weights[f"{prefix}.sampling_offsets.weight"], weights[f"{prefix}.sampling_offsets.bias"]
    )
    offsets = g.shuffle(offsets, reshape=(1, num_queries, num_heads, num_levels, num_points, 2))

    attn_w = g.linear(
        posed_queries, weights[f"{prefix}.attention_weights.weight"], weights[f"{prefix}.attention_weights.bias"]
    )
    attn_w = g.shuffle(attn_w, reshape=(1, num_queries, num_heads, num_levels * num_points))
    attn_w = g.softmax(attn_w, axis=3)
    attn_w = g.shuffle(attn_w, first=(0, 2, 1, 3), reshape=(num_heads, 1, num_queries, num_levels * num_points))

    # reference_points is [1, Q, 4] (cx, cy, w, h) -> broadcast over heads, levels, points.
    ref_xy = g.shuffle(g.slice(reference_points, (0, 0, 0), (1, num_queries, 2)), reshape=(1, num_queries, 1, 1, 1, 2))
    ref_wh = g.shuffle(g.slice(reference_points, (0, 0, 2), (1, num_queries, 2)), reshape=(1, num_queries, 1, 1, 1, 2))

    # sampling_locations = ref_xy + offsets * (0.5 / num_points) * ref_wh
    scaled = g.mul(g.mul(offsets, g.scalar(0.5 / float(num_points), 6)), ref_wh)
    locations = g.add(ref_xy, scaled)
    grid = g.sub(g.mul(locations, g.scalar(2.0, 6)), g.scalar(1.0, 6))

    sampled_levels = []
    start = 0
    for level_idx, (h, w) in enumerate(shapes):
        count = h * w
        v_level = g.slice(value, (0, start, 0), (1, count, d_model))
        start += count
        v_level = g.shuffle(v_level, reshape=(count, num_heads, head_dim), second=(1, 2, 0))
        v_level = g.shuffle(v_level, reshape=(num_heads, head_dim, h, w))

        level_grid = g.slice(grid, (0, 0, 0, level_idx, 0, 0), (1, num_queries, num_heads, 1, num_points, 2))
        level_grid = g.shuffle(level_grid, reshape=(num_queries, num_heads, num_points, 2), second=(1, 0, 2, 3))

        sampler = g.network.add_grid_sample(v_level, level_grid)
        sampler.interpolation_mode = trt.InterpolationMode.LINEAR
        sampler.sample_mode = trt.SampleMode.FILL
        sampler.align_corners = False
        sampled_levels.append(sampler.get_output(0))

    stacked = g.concat(sampled_levels, axis=3)
    weighted = g.mul(stacked, attn_w)
    reduced = g.reduce(weighted, trt.ReduceOperation.SUM, axis=3, keep_dims=False)
    merged = g.shuffle(reduced, first=(2, 0, 1), reshape=(1, num_queries, d_model))
    return g.linear(merged, weights[f"{prefix}.output_proj.weight"], weights[f"{prefix}.output_proj.bias"])


def build_decoder(
    g: Graph,
    encoder_features: list,
    class_features,
    task_features,
    task_attn_bias,
    weights: dict[str, np.ndarray],
    cfg: dict,
):
    """Build OmDetTurboDecoder, returning (decoder_class_logits, decoder_coord_logits)."""
    import tensorrt as trt

    d_model = cfg["d_model"]
    num_queries = cfg["num_queries"]
    num_heads = cfg["decoder_num_heads"]
    head_dim = d_model // num_heads
    num_points = cfg["decoder_num_points"]
    num_layers = cfg["decoder_num_layers"]
    ln_eps = cfg["layer_norm_eps"]
    bn_eps = cfg["batch_norm_eps"]
    shapes = cfg["shapes"]
    task_len = cfg["text"]["max_position_embeddings"]
    distance_type = cfg["class_distance_type"]

    # 1. Decoder channel projections (Conv1x1 + BN, no activation) -> flattened memory [1, sum(H*W), D].
    flat_levels = []
    for idx, feat in enumerate(encoder_features):
        p = f"decoder.channel_projection_layers.{idx}"
        w, b = fold_batch_norm(
            weights[f"{p}.0.weight"],
            weights[f"{p}.1.weight"],
            weights[f"{p}.1.bias"],
            weights[f"{p}.1.running_mean"],
            weights[f"{p}.1.running_var"],
            bn_eps,
        )
        proj = g.conv2d(feat, w, b)
        flat_levels.append(g.spatial_to_tokens(proj))
    vision_memory = g.concat(flat_levels, axis=1)
    total_tokens = sum(h * w for h, w in shapes)

    # 2. Task encoder: MLP (ReLU) + residual LN + optional task_project.
    mlp_out = g.relu(
        g.linear(
            task_features,
            weights["decoder.task_encoder.mlp.linear1.weight"],
            weights["decoder.task_encoder.mlp.linear1.bias"],
        )
    )
    mlp_out = g.linear(
        mlp_out,
        weights["decoder.task_encoder.mlp.linear2.weight"],
        weights["decoder.task_encoder.mlp.linear2.bias"],
    )
    task_h = g.layer_norm(
        g.add(task_features, mlp_out),
        weights["decoder.task_encoder.res1.norm1.weight"],
        weights["decoder.task_encoder.res1.norm1.bias"],
        ln_eps,
    )
    if cfg["class_embed_dim"] != d_model:
        task_h = g.linear(task_h, weights["decoder.task_project.weight"], weights["decoder.task_project.bias"])

    # 3. Query selection: anchors + valid_mask -> encoder_vision_features -> top-k by max class similarity.
    anchors_np, valid_mask_np = build_anchors(shapes)
    valid_bool = g.constant(valid_mask_np, (1, total_tokens, 1), dtype=np.bool_)
    zeros = g.constant(np.zeros((1, 1, 1), dtype=np.float32))
    masked_memory = g.network.add_select(valid_bool, vision_memory, zeros).get_output(0)

    enc_vis = g.linear(
        masked_memory,
        weights["decoder.encoder_vision_features.0.weight"],
        weights["decoder.encoder_vision_features.0.bias"],
    )
    enc_vis = g.layer_norm(
        enc_vis,
        weights["decoder.encoder_vision_features.1.weight"],
        weights["decoder.encoder_vision_features.1.bias"],
        ln_eps,
    )

    enc_cls_proj = g.linear(
        class_features,
        weights["decoder.encoder_class_head.weight"],
        weights["decoder.encoder_class_head.bias"],
    )
    enc_cls_sim = _class_similarity(g, enc_vis, enc_cls_proj, distance_type)
    max_cls_sim = g.reduce(enc_cls_sim, trt.ReduceOperation.MAX, axis=2, keep_dims=False)
    topk_layer = g.network.add_topk(max_cls_sim, trt.TopKOperation.MAX, num_queries, 1 << 1)
    topk_ind = topk_layer.get_output(1)

    # Box coordinates stay in FP32: the invalid-anchor sentinel and the inverse
    # sigmoid of coordinates near 0 or 1 exceed the FP16 range.
    enc_bboxes = g.add(
        g.cast(_mlp(g, enc_vis, weights, "decoder.encoder_bbox_head", 3), np.float32),
        g.constant(anchors_np, (1, total_tokens, 4), np.float32),
    )

    gather_refs = g.network.add_gather_v2(enc_bboxes, topk_ind, trt.GatherMode.DEFAULT)
    gather_refs.axis = 1
    gather_refs.num_elementwise_dims = 1
    reference_points = g.sigmoid(gather_refs.get_output(0))

    gather_emb = g.network.add_gather_v2(enc_vis, topk_ind, trt.GatherMode.DEFAULT)
    gather_emb.axis = 1
    gather_emb.num_elementwise_dims = 1
    decoder_emb = gather_emb.get_output(0)

    # 4. Deformable transformer decoder stack with joint query+task self-attention.
    final_class_logits = None
    final_boxes = None
    for layer_idx in range(num_layers):
        lp = f"decoder.layers.{layer_idx}"
        reference_compute = g.to_compute(reference_points)
        query_pos = _mlp(g, reference_compute, weights, "decoder.query_position_head", 2)

        # Joint self-attention over [queries (Q), task_tokens (77)].
        qk_vis = g.add(decoder_emb, query_pos)
        q_in = g.concat([qk_vis, task_h], axis=1)
        k_in = g.concat([qk_vis, task_h], axis=1)
        v_in = g.concat([decoder_emb, task_h], axis=1)

        q = g.linear(q_in, weights[f"{lp}.self_attn.query.weight"], weights[f"{lp}.self_attn.query.bias"])
        k = g.linear(k_in, weights[f"{lp}.self_attn.key.weight"], weights[f"{lp}.self_attn.key.bias"])
        v = g.linear(v_in, weights[f"{lp}.self_attn.value.weight"], weights[f"{lp}.self_attn.value.bias"])
        ctx = g.multihead_attention(q, k, v, num_heads=num_heads, head_dim=head_dim, attn_mask=task_attn_bias)
        self_out = g.linear(ctx, weights[f"{lp}.self_attn.out_proj.weight"], weights[f"{lp}.self_attn.out_proj.bias"])
        joint = g.layer_norm(
            g.add(v_in, self_out),
            weights[f"{lp}.norm1.weight"],
            weights[f"{lp}.norm1.bias"],
            ln_eps,
        )

        decoder_emb = g.slice(joint, (0, 0, 0), (1, num_queries, d_model))
        task_h = g.slice(joint, (0, num_queries, 0), (1, task_len, d_model))

        # Deformable cross-attention over encoder vision memory.
        posed = g.add(decoder_emb, query_pos)
        cross_out = _deformable_cross_attention(
            g,
            posed,
            vision_memory,
            reference_compute,
            weights,
            f"{lp}.cross_attn",
            shapes,
            num_queries=num_queries,
            num_heads=num_heads,
            num_points=num_points,
            d_model=d_model,
        )
        residual = g.layer_norm(
            g.add(decoder_emb, cross_out),
            weights[f"{lp}.norm2.weight"],
            weights[f"{lp}.norm2.bias"],
            ln_eps,
        )

        # Feedforward network (ReLU).
        ffn = g.relu(g.linear(residual, weights[f"{lp}.linear1.weight"], weights[f"{lp}.linear1.bias"]))
        ffn = g.linear(ffn, weights[f"{lp}.linear2.weight"], weights[f"{lp}.linear2.bias"])
        decoder_emb = g.layer_norm(
            g.add(residual, ffn),
            weights[f"{lp}.norm3.weight"],
            weights[f"{lp}.norm3.bias"],
            ln_eps,
        )

        # Iterative bounding box refinement.
        bbox_delta = _mlp(g, decoder_emb, weights, f"decoder.decoder_bbox_head.{layer_idx}", 3)
        refined_bbox = g.sigmoid(
            g.add(g.cast(bbox_delta, np.float32), g.inverse_sigmoid(reference_points, dtype=np.float32))
        )

        if layer_idx == num_layers - 1:
            dec_cls_proj = g.linear(
                class_features,
                weights[f"decoder.decoder_class_head.{layer_idx}.weight"],
                weights[f"decoder.decoder_class_head.{layer_idx}.bias"],
            )
            final_class_logits = _class_similarity(g, decoder_emb, dec_cls_proj, distance_type)
            final_boxes = refined_bbox
        else:
            reference_points = refined_bbox

    return final_class_logits, final_boxes
