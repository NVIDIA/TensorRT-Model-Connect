# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for LW-DETR object detection.

The ViT backbone and the multi-scale projector run in the work precision (fp16 or
fp32). The two-stage proposal selection, the deformable decoder and the heads always
run in float32, so top-k selection and box refinement keep the reference precision.
The engine input and outputs are float32 in both precisions.
"""

import numpy as np
import tensorrt as trt

from .checkpoint import ModelConfig
from .weights import batch_norm_affine, interpolate_position_embeddings

E = trt.ElementWiseOperation
U = trt.UnaryOperation


def build_encoder_proposals(spatial_shapes: tuple[tuple[int, int], ...]):
    """Compute static encoder anchor proposals and validity mask for unpadded inputs."""
    proposals = []
    for level, (height, width) in enumerate(spatial_shapes):
        grid_y, grid_x = np.meshgrid(
            np.arange(height, dtype=np.float32),
            np.arange(width, dtype=np.float32),
            indexing="ij",
        )
        cx = (grid_x + np.float32(0.5)) / np.float32(width)
        cy = (grid_y + np.float32(0.5)) / np.float32(height)
        wh = np.full((height, width), np.float32(0.05 * (2.0**level)), dtype=np.float32)
        level_prop = np.stack((cx, cy, wh, wh), axis=-1).reshape(1, height * width, 4)
        proposals.append(level_prop)
    all_proposals = np.concatenate(proposals, axis=1)
    valid = np.all((all_proposals > 0.01) & (all_proposals < 0.99), axis=-1, keepdims=True)
    return all_proposals.astype(np.float32, copy=False), valid


class Graph:
    def __init__(
        self,
        network: trt.INetworkDefinition,
        weights: dict[str, np.ndarray],
        work_dtype=np.float32,
    ):
        self.network = network
        self.weights = weights
        self.work_dtype = np.dtype(work_dtype)
        if self.work_dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
            raise ValueError(f"LW-DETR work dtype must be float16 or float32, got {work_dtype}")
        # Float constants and weights take this dtype; outputs() switches it per region.
        self.dtype = np.dtype(np.float32)

    def constant(self, data, dtype=None):
        array = np.ascontiguousarray(np.asarray(data, dtype=self.dtype if dtype is None else dtype))
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, tensor, dtype):
        target = trt.float16 if np.dtype(dtype) == np.float16 else trt.float32
        if tensor.dtype == target:
            return tensor
        return self.network.add_cast(tensor, target).get_output(0)

    def elt(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def unary(self, tensor, op):
        return self.network.add_unary(tensor, op).get_output(0)

    def activate(self, tensor, name: str):
        if name == "relu":
            return self.network.add_activation(tensor, trt.ActivationType.RELU).get_output(0)
        if name == "silu":
            sig = self.network.add_activation(tensor, trt.ActivationType.SIGMOID).get_output(0)
            return self.elt(tensor, sig, E.PROD)
        if name == "gelu":
            return self.network.add_activation(tensor, trt.ActivationType.GELU_ERF).get_output(0)
        raise ValueError(f"Unsupported activation: {name!r}")

    def shuffle(self, tensor, *, first=None, reshape=None, second=None):
        layer = self.network.add_shuffle(tensor)
        if first is not None:
            layer.first_transpose = trt.Permutation(first)
        if reshape is not None:
            layer.reshape_dims = reshape
        if second is not None:
            layer.second_transpose = trt.Permutation(second)
        return layer.get_output(0)

    def concat(self, inputs, axis: int):
        layer = self.network.add_concatenation(inputs)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, tensor, start, size):
        stride = (1,) * len(start)
        return self.network.add_slice(tensor, start, size, stride).get_output(0)

    def weight(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        value = self.weights[name]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid LW-DETR FP32 tensor {name}; expected shape {shape}")
        return value

    def linear(self, tensor, prefix: str, out_dim: int, *, bias: bool = True):
        in_dim = int(tensor.shape[-1])
        w = self.constant(self.weight(f"{prefix}.weight", (out_dim, in_dim)))
        w_view = self.shuffle(w, reshape=(1,) * (len(tensor.shape) - 2) + (out_dim, in_dim))
        product = self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, w_view, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if not bias:
            return product
        b = self.weight(f"{prefix}.bias", (out_dim,))
        b_const = self.constant(b.reshape((1,) * (len(tensor.shape) - 1) + (out_dim,)))
        return self.elt(product, b_const, E.SUM)

    def layer_norm(self, tensor, prefix: str, eps: float):
        width = int(tensor.shape[-1])
        rank = len(tensor.shape)
        broadcast = (1,) * (rank - 1) + (width,)
        scale = self.constant(self.weight(f"{prefix}.weight", (width,)).reshape(broadcast))
        bias = self.constant(self.weight(f"{prefix}.bias", (width,)).reshape(broadcast))
        layer = self.network.add_normalization_v2(tensor, scale, bias, 1 << (rank - 1))
        layer.epsilon = float(eps)
        return layer.get_output(0)

    def conv_norm(self, tensor, prefix: str, out_ch: int, kernel: int, stride: int, eps: float, act):
        in_ch = int(tensor.shape[1])
        w = self.weight(f"{prefix}.conv.weight", (out_ch, in_ch, kernel, kernel)).astype(self.dtype)
        zero_bias = np.zeros(out_ch, dtype=self.dtype)
        layer = self.network.add_convolution_nd(tensor, out_ch, (kernel, kernel), w, zero_bias)
        layer.stride_nd = (stride, stride)
        pad = kernel // 2
        layer.padding_nd = (pad, pad)
        out = layer.get_output(0)
        gamma = self.weight(f"{prefix}.norm.weight", (out_ch,))
        beta = self.weight(f"{prefix}.norm.bias", (out_ch,))
        mean = self.weight(f"{prefix}.norm.running_mean", (out_ch,))
        var = self.weight(f"{prefix}.norm.running_var", (out_ch,))
        scale, shift = batch_norm_affine(gamma, beta, mean, var, eps)
        out = self.elt(out, self.constant(scale.reshape(1, out_ch, 1, 1)), E.PROD)
        out = self.elt(out, self.constant(shift.reshape(1, out_ch, 1, 1)), E.SUM)
        return self.activate(out, act) if act is not None else out

    def deconv_2x(self, tensor, prefix: str, out_ch: int):
        in_ch = int(tensor.shape[1])
        w = self.weight(f"{prefix}.weight", (in_ch, out_ch, 2, 2)).astype(self.dtype)
        b = self.weight(f"{prefix}.bias", (out_ch,)).astype(self.dtype)
        layer = self.network.add_deconvolution_nd(tensor, out_ch, (2, 2), w, b)
        layer.stride_nd = (2, 2)
        layer.padding_nd = (0, 0)
        return layer.get_output(0)

    def mlp_head(self, tensor, prefix: str, widths: tuple[int, ...]):
        x = tensor
        for idx, width in enumerate(widths):
            if idx > 0:
                x = self.activate(x, "relu")
            x = self.linear(x, f"{prefix}.layers.{idx}", width)
        return x

    def refine_bboxes(self, reference_points, deltas):
        shape = tuple(int(d) for d in reference_points.shape)
        prefix = shape[:-1]
        zeros = (0,) * len(prefix)
        ref_xy = self.slice(reference_points, (*zeros, 0), (*prefix, 2))
        ref_wh = self.slice(reference_points, (*zeros, 2), (*prefix, 2))
        delta_xy = self.slice(deltas, (*zeros, 0), (*prefix, 2))
        delta_wh = self.slice(deltas, (*zeros, 2), (*prefix, 2))
        new_xy = self.elt(self.elt(delta_xy, ref_wh, E.PROD), ref_xy, E.SUM)
        new_wh = self.elt(self.unary(delta_wh, U.EXP), ref_wh, E.PROD)
        return self.concat([new_xy, new_wh], axis=len(shape) - 1)

    def mha(self, q, k, v, num_heads: int, out_prefix: str, *, out_bias: bool = True):
        batch, seq_len, hidden = (int(d) for d in q.shape)
        head_dim = hidden // num_heads
        q = self.shuffle(q, reshape=(batch, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        k = self.shuffle(k, reshape=(batch, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        v = self.shuffle(v, reshape=(batch, seq_len, num_heads, head_dim), second=(0, 2, 1, 3))
        scale = self.constant(np.array([[[[head_dim**-0.5]]]], dtype=np.float32))
        q_scaled = self.elt(q, scale, E.PROD)
        scores = self.network.add_matrix_multiply(
            q_scaled, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        ctx = self.network.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        ctx = self.shuffle(ctx, first=(0, 2, 1, 3), reshape=(batch, seq_len, hidden))
        return self.linear(ctx, out_prefix, hidden, bias=out_bias)

    def vit_backbone(self, pixels, config: ModelConfig) -> list:
        bb = config.backbone
        hp, wp = config.patch_grid
        n_side = bb.num_windows_side
        win_h = hp // n_side
        win_w = wp // n_side
        win_seq = win_h * win_w

        proj_w = self.weight(
            "model.backbone.backbone.embeddings.projection.weight",
            (bb.hidden_size, bb.num_channels, bb.patch_size, bb.patch_size),
        )
        proj_b = self.weight(
            "model.backbone.backbone.embeddings.projection.bias", (bb.hidden_size,)
        )
        conv = self.network.add_convolution_nd(
            self.cast(pixels, self.dtype),
            bb.hidden_size,
            (bb.patch_size, bb.patch_size),
            proj_w.astype(self.dtype),
            proj_b.astype(self.dtype),
        )
        conv.stride_nd = (bb.patch_size, bb.patch_size)
        emb = conv.get_output(0)

        if bb.use_absolute_position_embeddings:
            pre_patches = (bb.pretrain_image_size // bb.patch_size) ** 2
            pos_raw = self.weight(
                "model.backbone.backbone.embeddings.position_embeddings",
                (1, pre_patches + 1, bb.hidden_size),
            )
            pos_interp = interpolate_position_embeddings(pos_raw, hp, wp)
            emb = self.elt(emb, self.constant(pos_interp), E.SUM)

        # (1, C, Hp, Wp) -> (1, Hp, Wp, C) -> (num_windows, win_h*win_w, C)
        x = self.shuffle(
            emb,
            first=(0, 2, 3, 1),
            reshape=(1, n_side, win_h, n_side, win_w, bb.hidden_size),
        )
        x = self.shuffle(
            x,
            first=(0, 1, 3, 2, 4, 5),
            reshape=(bb.num_windows, win_seq, bb.hidden_size),
        )

        window_blocks = set(bb.window_block_indices)
        stages = [x]
        for idx in range(bb.num_hidden_layers):
            prefix = f"model.backbone.backbone.encoder.layer.{idx}"
            h = self.layer_norm(x, f"{prefix}.layernorm_before", bb.layer_norm_eps)
            is_window = idx in window_blocks
            if not is_window:
                h = self.shuffle(h, reshape=(1, bb.num_windows * win_seq, bb.hidden_size))
            attn_prefix = f"{prefix}.attention.attention"
            q = self.linear(h, f"{attn_prefix}.query", bb.hidden_size, bias=bb.qkv_bias)
            k = self.linear(h, f"{attn_prefix}.key", bb.hidden_size, bias=False)
            v = self.linear(h, f"{attn_prefix}.value", bb.hidden_size, bias=bb.qkv_bias)
            attn_out = self.mha(q, k, v, bb.num_attention_heads, f"{prefix}.attention.output")
            gamma_1 = self.weight(f"{prefix}.gamma_1", (bb.hidden_size,)).reshape(1, 1, bb.hidden_size)
            attn_out = self.elt(attn_out, self.constant(gamma_1), E.PROD)
            if not is_window:
                attn_out = self.shuffle(attn_out, reshape=(bb.num_windows, win_seq, bb.hidden_size))
            x = self.elt(x, attn_out, E.SUM)

            mlp_in = self.layer_norm(x, f"{prefix}.layernorm_after", bb.layer_norm_eps)
            mlp_h = self.activate(
                self.linear(mlp_in, f"{prefix}.intermediate.fc1", bb.mlp_dim), bb.hidden_act
            )
            mlp_out = self.linear(mlp_h, f"{prefix}.intermediate.fc2", bb.hidden_size)
            gamma_2 = self.weight(f"{prefix}.gamma_2", (bb.hidden_size,)).reshape(1, 1, bb.hidden_size)
            x = self.elt(x, self.elt(mlp_out, self.constant(gamma_2), E.PROD), E.SUM)
            stages.append(x)

        features = []
        for stage_idx in bb.out_indices:
            feat = self.shuffle(
                stages[stage_idx],
                reshape=(1, n_side, n_side, win_h, win_w, bb.hidden_size),
                second=(0, 5, 1, 3, 2, 4),
            )
            features.append(self.shuffle(feat, reshape=(1, bb.hidden_size, hp, wp)))
        return features

    def projector(self, features: list, config: ModelConfig) -> list:
        bb = config.backbone
        d_model = config.d_model
        c2f_hidden = config.c2f_hidden_channels
        projected = []
        for scale_idx, scale in enumerate(config.projector_scale_factors):
            sp = f"model.backbone.projector.scale_layers.{scale_idx}"
            sampled = []
            for feat_idx, feat in enumerate(features):
                smp = f"{sp}.sampling_layers.{feat_idx}.layers"
                y = feat
                if scale == 2.0:
                    if bb.hidden_size > 512:
                        y = self.conv_norm(
                            y, f"{smp}.0", bb.hidden_size // 2, 1, 1, config.batch_norm_eps, "relu"
                        )
                        y = self.deconv_2x(y, f"{smp}.1", bb.hidden_size // 4)
                    else:
                        y = self.deconv_2x(y, f"{smp}.0", bb.hidden_size // 2)
                elif scale == 0.5:
                    y = self.conv_norm(
                        y, f"{smp}.0", bb.hidden_size, 3, 2, config.batch_norm_eps, "relu"
                    )
                sampled.append(y)

            x = self.concat(sampled, axis=1) if len(sampled) > 1 else sampled[0]
            c2f = f"{sp}.projector_layer"
            x = self.conv_norm(
                x, f"{c2f}.conv1", 2 * c2f_hidden, 1, 1, config.batch_norm_eps, config.activation_function
            )
            _, _, h_l, w_l = (int(d) for d in x.shape)
            chunks = [
                self.slice(x, (0, 0, 0, 0), (1, c2f_hidden, h_l, w_l)),
                self.slice(x, (0, c2f_hidden, 0, 0), (1, c2f_hidden, h_l, w_l)),
            ]
            cur = chunks[-1]
            for block_idx in range(config.c2f_num_blocks):
                cur = self.conv_norm(
                    cur,
                    f"{c2f}.bottlenecks.{block_idx}.conv1",
                    c2f_hidden,
                    3,
                    1,
                    config.batch_norm_eps,
                    config.activation_function,
                )
                cur = self.conv_norm(
                    cur,
                    f"{c2f}.bottlenecks.{block_idx}.conv2",
                    c2f_hidden,
                    3,
                    1,
                    config.batch_norm_eps,
                    config.activation_function,
                )
                chunks.append(cur)
            x = self.concat(chunks, axis=1)
            x = self.conv_norm(
                x, f"{c2f}.conv2", d_model, 1, 1, config.batch_norm_eps, config.activation_function
            )
            # LwDetrLayerNorm(channels_first, eps=1e-6)
            x = self.shuffle(x, first=(0, 2, 3, 1))
            x = self.layer_norm(x, f"{sp}.layer_norm", 1e-6)
            x = self.shuffle(x, first=(0, 3, 1, 2))
            projected.append(x)
        return projected

    def sine_pos_embed_4d(self, ref_points, d_model: int):
        """gen_sine_position_embeddings: output order (y, x, w, h), shape (1, Q, 2*d_model)."""
        num_queries = int(ref_points.shape[1])
        dim = d_model // 2
        indices = np.arange(dim, dtype=np.float64)
        dim_t = (10000.0 ** (2.0 * (indices // 2) / dim)).astype(np.float32)
        dim_t_const = self.constant(dim_t.reshape(1, 1, dim))
        even_mask = self.constant((np.arange(dim) % 2 == 0).reshape(1, 1, dim), dtype=np.bool_)
        scale_const = self.constant(np.array([[[2.0 * np.pi]]], dtype=np.float32))

        coords = []
        # Reference order is (pos_y, pos_x, pos_w, pos_h)
        for coord_idx in (1, 0, 2, 3):
            c = self.slice(ref_points, (0, 0, coord_idx), (1, num_queries, 1))
            angles = self.elt(self.elt(c, scale_const, E.PROD), dim_t_const, E.DIV)
            pos_c = self.network.add_select(
                even_mask, self.unary(angles, U.SIN), self.unary(angles, U.COS)
            ).get_output(0)
            coords.append(pos_c)
        return self.concat(coords, axis=2)

    def deformable_cross_attn(
        self,
        hidden_states,
        query_pos,
        encoder_hidden_states,
        reference_points,
        prefix: str,
        config: ModelConfig,
    ):
        num_queries = config.num_queries
        d_model = config.d_model
        n_heads = config.decoder_cross_attention_heads
        head_dim = d_model // n_heads
        n_levels = len(config.projector_scale_factors)
        n_points = config.decoder_n_points

        posed = self.elt(hidden_states, query_pos, E.SUM)
        value = self.linear(encoder_hidden_states, f"{prefix}.value_proj", d_model)
        offsets = self.linear(
            posed, f"{prefix}.sampling_offsets", n_heads * n_levels * n_points * 2
        )
        offsets = self.shuffle(offsets, reshape=(num_queries, n_heads, n_levels, n_points, 2))

        attn_w = self.linear(posed, f"{prefix}.attention_weights", n_heads * n_levels * n_points)
        attn_w = self.shuffle(attn_w, reshape=(num_queries, n_heads, n_levels * n_points))
        sm = self.network.add_softmax(attn_w)
        sm.axes = 1 << 2
        attn_w = sm.get_output(0)

        ref_xy = self.shuffle(
            self.slice(reference_points, (0, 0, 0), (1, num_queries, 2)),
            reshape=(num_queries, 1, 1, 1, 2),
        )
        ref_wh = self.shuffle(
            self.slice(reference_points, (0, 0, 2), (1, num_queries, 2)),
            reshape=(num_queries, 1, 1, 1, 2),
        )
        step_scale = self.constant(np.array([[[[[0.5 / n_points]]]]], dtype=np.float32))
        scaled_offsets = self.elt(self.elt(offsets, step_scale, E.PROD), ref_wh, E.PROD)
        locations = self.elt(ref_xy, scaled_offsets, E.SUM)
        two = self.constant(np.array([[[[[2.0]]]]], dtype=np.float32))
        one = self.constant(np.array([[[[[1.0]]]]], dtype=np.float32))
        grid = self.elt(self.elt(locations, two, E.PROD), one, E.SUB)

        sampled = []
        token_offset = 0
        for level_idx, (h_l, w_l) in enumerate(config.spatial_shapes):
            count = h_l * w_l
            v_l = self.slice(value, (0, token_offset, 0), (1, count, d_model))
            v_l = self.shuffle(v_l, reshape=(count, n_heads, head_dim), second=(1, 2, 0))
            v_l = self.shuffle(v_l, reshape=(n_heads, head_dim, h_l, w_l))
            grid_l = self.slice(grid, (0, 0, level_idx, 0, 0), (num_queries, n_heads, 1, n_points, 2))
            grid_l = self.shuffle(
                grid_l, reshape=(num_queries, n_heads, n_points, 2), second=(1, 0, 2, 3)
            )
            gs = self.network.add_grid_sample(v_l, grid_l)
            gs.interpolation_mode = trt.InterpolationMode.LINEAR
            gs.sample_mode = trt.SampleMode.FILL
            gs.align_corners = False
            sampled.append(gs.get_output(0))
            token_offset += count

        joined = self.concat(sampled, axis=3) if len(sampled) > 1 else sampled[0]
        w_view = self.shuffle(
            attn_w, first=(1, 0, 2), reshape=(n_heads, 1, num_queries, n_levels * n_points)
        )
        weighted = self.elt(joined, w_view, E.PROD)
        reduced = self.network.add_reduce(
            weighted, trt.ReduceOperation.SUM, 1 << 3, keep_dims=False
        ).get_output(0)
        out = self.shuffle(reduced, reshape=(1, d_model, num_queries), second=(0, 2, 1))
        return self.linear(out, f"{prefix}.output_proj", d_model)

    def outputs(self, pixels, config: ModelConfig):
        self.dtype = self.work_dtype
        features = self.vit_backbone(pixels, config)
        projected = self.projector(features, config)
        projected = [self.cast(feat, np.float32) for feat in projected]
        self.dtype = np.dtype(np.float32)

        flat_levels = []
        for feat, (h_l, w_l) in zip(projected, config.spatial_shapes, strict=True):
            flat_levels.append(self.shuffle(feat, reshape=(1, config.d_model, h_l * w_l), second=(0, 2, 1)))
        source_flatten = self.concat(flat_levels, axis=1) if len(flat_levels) > 1 else flat_levels[0]

        proposals_np, valid_np = build_encoder_proposals(config.spatial_shapes)
        if not np.all(valid_np):
            raise ValueError(
                f"LW-DETR feature grid {config.spatial_shapes} contains invalid border anchors"
            )
        proposals_t = self.constant(proposals_np)

        # Two-stage proposal selection (group 0 at inference)
        group_query = self.linear(source_flatten, "model.enc_output.0", config.d_model)
        group_query = self.layer_norm(group_query, "model.enc_output_norm.0", 1e-5)
        enc_class = self.linear(group_query, "model.enc_out_class_embed.0", config.num_classes)
        enc_delta = self.mlp_head(
            group_query, "model.enc_out_bbox_embed.0", (config.d_model, config.d_model, 4)
        )
        enc_coord = self.refine_bboxes(proposals_t, enc_delta)
        max_scores = self.network.add_reduce(
            enc_class, trt.ReduceOperation.MAX, 1 << 2, keep_dims=False
        ).get_output(0)
        topk = self.network.add_topk(max_scores, trt.TopKOperation.MAX, config.num_queries, 1 << 1)
        topk_indices = self.shuffle(topk.get_output(1), reshape=(config.num_queries,))
        topk_coords = self.network.add_gather(enc_coord, topk_indices, 1).get_output(0)

        total_queries = config.num_queries * config.group_detr
        ref_embed_all = self.weight("model.reference_point_embed.weight", (total_queries, 4))
        ref_embed_0 = self.constant(ref_embed_all[: config.num_queries][None])
        reference_points = self.refine_bboxes(topk_coords, ref_embed_0)

        query_feat_all = self.weight("model.query_feat.weight", (total_queries, config.d_model))
        hidden_states = self.constant(query_feat_all[: config.num_queries][None])

        query_sine = self.sine_pos_embed_4d(reference_points, config.d_model)
        query_pos = self.mlp_head(
            query_sine, "model.decoder.ref_point_head", (config.d_model, config.d_model)
        )

        for layer_idx in range(config.decoder_layers):
            dl = f"model.decoder.layers.{layer_idx}"
            posed = self.elt(hidden_states, query_pos, E.SUM)
            q = self.linear(posed, f"{dl}.self_attn.q_proj", config.d_model, bias=config.attention_bias)
            k = self.linear(posed, f"{dl}.self_attn.k_proj", config.d_model, bias=config.attention_bias)
            v = self.linear(
                hidden_states, f"{dl}.self_attn.v_proj", config.d_model, bias=config.attention_bias
            )
            self_out = self.mha(
                q,
                k,
                v,
                config.decoder_self_attention_heads,
                f"{dl}.self_attn.o_proj",
                out_bias=config.attention_bias,
            )
            hidden_states = self.layer_norm(
                self.elt(hidden_states, self_out, E.SUM), f"{dl}.self_attn_layer_norm", 1e-5
            )

            cross_out = self.deformable_cross_attn(
                hidden_states,
                query_pos,
                source_flatten,
                reference_points,
                f"{dl}.cross_attn",
                config,
            )
            hidden_states = self.layer_norm(
                self.elt(hidden_states, cross_out, E.SUM), f"{dl}.cross_attn_layer_norm", 1e-5
            )

            mlp_h = self.activate(
                self.linear(hidden_states, f"{dl}.mlp.fc1", config.decoder_ffn_dim),
                config.decoder_activation_function,
            )
            mlp_out = self.linear(mlp_h, f"{dl}.mlp.fc2", config.d_model)
            hidden_states = self.layer_norm(
                self.elt(hidden_states, mlp_out, E.SUM), f"{dl}.layer_norm", 1e-5
            )

        last_hidden = self.layer_norm(hidden_states, "model.decoder.layernorm", 1e-5)
        logits = self.linear(last_hidden, "class_embed", config.num_classes)
        deltas = self.mlp_head(last_hidden, "bbox_embed", (config.d_model, config.d_model, 4))
        pred_boxes = self.refine_bboxes(reference_points, deltas)
        return logits, pred_boxes
