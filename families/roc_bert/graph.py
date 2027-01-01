# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed fp16 or FP32 TensorRT graph builder for RoCBertForPreTraining."""

from __future__ import annotations

import math

import numpy as np

from .config import RoCBertConfig

_OPT_SEQUENCE_LENGTH = 64
PRECISIONS = ("fp16", "fp32")


class _GraphBuilder:
    """Construct the RoCBert embeddings, bidirectional encoder, pooler, and MLM head."""

    def __init__(
        self,
        trt_mod,
        network,
        cfg: RoCBertConfig,
        weights: dict[str, np.ndarray],
        precision: str = "fp32",
    ):
        self.trt = trt_mod
        self.network = network
        self.cfg = cfg
        self.weights = weights
        self.constants: list[np.ndarray] = []
        # Network precision: weights, activations, attention and GEMMs. Layer norms take
        # their statistics in float32 and every output leaves the engine as float32.
        self.np_dtype = np.float16 if precision == "fp16" else np.float32
        self.dtype = trt_mod.float16 if precision == "fp16" else trt_mod.float32

    def _const(self, values, dtype, rank: int):
        arr = np.asarray(values, dtype=np.float32)
        shape = (1,) * max(0, rank - arr.ndim) + arr.shape
        buf = np.ascontiguousarray(arr.reshape(shape), dtype=dtype)
        self.constants.append(buf)
        return self.network.add_constant(shape, buf).get_output(0)

    def f32_const(self, values, *, rank: int = 0):
        return self._const(values, np.float32, rank)

    def const(self, values, *, rank: int = 0):
        """Constant in the network precision."""
        return self._const(values, self.np_dtype, rank)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def i64_const(self, values: list[int] | tuple[int, ...]):
        buf = np.ascontiguousarray(np.asarray(values, dtype=np.int64))
        self.constants.append(buf)
        return self.network.add_constant(buf.shape, buf).get_output(0)

    def eltwise(self, lhs, rhs, op):
        return self.network.add_elementwise(lhs, rhs, op).get_output(0)

    def add(self, lhs, rhs):
        return self.eltwise(lhs, rhs, self.trt.ElementWiseOperation.SUM)

    def mul(self, lhs, rhs):
        return self.eltwise(lhs, rhs, self.trt.ElementWiseOperation.PROD)

    def linear(
        self,
        x,
        prefix: str,
        *,
        weight_override: np.ndarray | None = None,
        bias_key: str | None = None,
    ):
        w_arr = self.weights[f"{prefix}.weight"] if weight_override is None else weight_override
        b_arr = self.weights[bias_key if bias_key is not None else f"{prefix}.bias"]
        w = self.const(w_arr)
        b = self.const(b_arr, rank=2)
        mm = self.network.add_matrix_multiply(
            x, self.trt.MatrixOperation.NONE, w, self.trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return self.add(mm, b)

    def layer_norm(self, x, prefix: str):
        trt = self.trt
        ops = trt.ElementWiseOperation
        x = self.cast(x, trt.float32)
        mean = self.network.add_reduce(x, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        centered = self.eltwise(x, mean, ops.SUB)
        sq = self.mul(centered, centered)
        var = self.network.add_reduce(sq, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        denom = self.network.add_unary(
            self.add(var, self.f32_const(self.cfg.layer_norm_eps, rank=2)),
            trt.UnaryOperation.SQRT,
        ).get_output(0)
        normed = self.eltwise(centered, denom, ops.DIV)
        scaled = self.mul(normed, self.f32_const(self.weights[f"{prefix}.weight"], rank=2))
        shifted = self.add(scaled, self.f32_const(self.weights[f"{prefix}.bias"], rank=2))
        return self.cast(shifted, self.dtype)

    def exact_gelu(self, x):
        trt = self.trt
        inv_sqrt2 = self.const(1.0 / math.sqrt(2.0), rank=2)
        erf = self.network.add_unary(self.mul(x, inv_sqrt2), trt.UnaryOperation.ERF).get_output(0)
        gate = self.add(self.const(1.0, rank=2), erf)
        return self.mul(self.mul(x, self.const(0.5, rank=2)), gate)

    def embeddings(self, input_ids, input_shape_ids, input_pron_ids, has_aux_ids):
        word_table = self.const(self.weights["roc_bert.embeddings.word_embeddings.weight"])
        word_emb = self.network.add_gather(word_table, input_ids, 0).get_output(0)

        # TensorRT add_shape() outputs INT64; concatenate with INT64 hidden_size for add_slice.
        seq_len = self.network.add_shape(input_ids).get_output(0)
        slice_size = self.network.add_concatenation(
            [seq_len, self.i64_const([self.cfg.hidden_size])]
        )
        slice_size.axis = 0
        pos_table = self.const(self.weights["roc_bert.embeddings.position_embeddings.weight"])
        pos_slice = self.network.add_slice(
            pos_table,
            start=(0, 0),
            shape=(1, self.cfg.hidden_size),
            stride=(1, 1),
        )
        pos_slice.set_input(2, slice_size.get_output(0))
        pos_emb = pos_slice.get_output(0)

        type_row0 = self.const(
            self.weights["roc_bert.embeddings.token_type_embeddings.weight"][0:1, :]
        )

        if self.cfg.concat_input:
            parts = [word_emb]
            if self.cfg.enable_shape:
                shape_table = self.const(self.weights["roc_bert.embeddings.shape_embed.weight"])
                parts.append(self.network.add_gather(shape_table, input_shape_ids, 0).get_output(0))
            if self.cfg.enable_pronunciation:
                pron_table = self.const(
                    self.weights["roc_bert.embeddings.pronunciation_embed.weight"]
                )
                parts.append(self.network.add_gather(pron_table, input_pron_ids, 0).get_output(0))
            if len(parts) > 1:
                cat = self.network.add_concatenation(parts)
                cat.axis = 1
                merged = cat.get_output(0)
            else:
                merged = word_emb
            projected = self.linear(merged, "roc_bert.embeddings.map_inputs_layer")
            summed = self.add(self.add(projected, type_row0), pos_emb)
            return self.layer_norm(summed, "roc_bert.embeddings.LayerNorm")

        base = self.layer_norm(
            self.add(self.add(word_emb, type_row0), pos_emb),
            "roc_bert.embeddings.LayerNorm",
        )
        acc = base
        denom = 1
        if self.cfg.enable_shape:
            shape_table = self.const(self.weights["roc_bert.embeddings.shape_embed.weight"])
            acc = self.add(
                acc, self.network.add_gather(shape_table, input_shape_ids, 0).get_output(0)
            )
            denom += 1
        if self.cfg.enable_pronunciation:
            pron_table = self.const(self.weights["roc_bert.embeddings.pronunciation_embed.weight"])
            acc = self.add(
                acc, self.network.add_gather(pron_table, input_pron_ids, 0).get_output(0)
            )
            denom += 1
        if denom == 1:
            return base

        with_aux = self.mul(acc, self.const(1.0 / float(denom), rank=2))
        aux_bool = self.network.add_cast(has_aux_ids, self.trt.bool).get_output(0)
        cond_shuf = self.network.add_shuffle(aux_bool)
        cond_shuf.reshape_dims = (1, 1)
        return self.network.add_select(cond_shuf.get_output(0), with_aux, base).get_output(0)

    def self_attention(self, hidden, key_mask, layer_idx: int):
        prefix = f"roc_bert.encoder.layer.{layer_idx}.attention"
        heads = self.cfg.num_attention_heads
        head_dim = self.cfg.head_dim

        qkv = []
        for proj in ("query", "key", "value"):
            lin = self.linear(hidden, f"{prefix}.self.{proj}")
            shuf = self.network.add_shuffle(lin)
            shuf.reshape_dims = (0, heads, head_dim)
            shuf.second_transpose = (1, 0, 2)
            qkv.append(shuf.get_output(0))
        q, k, v = qkv

        # Pre-scale Q before Q @ K^T and mask padded keys with the finite minimum of the
        # network type (never -inf).
        q_scaled = self.mul(q, self.const(1.0 / math.sqrt(float(head_dim)), rank=3))
        scores = self.network.add_matrix_multiply(
            q_scaled,
            self.trt.MatrixOperation.NONE,
            k,
            self.trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        masked_scores = self.network.add_select(
            key_mask,
            scores,
            self.const(float(np.finfo(self.np_dtype).min), rank=3),
        ).get_output(0)
        softmax = self.network.add_softmax(masked_scores)
        softmax.axes = 1 << 2
        probs = softmax.get_output(0)

        ctx = self.network.add_matrix_multiply(
            probs,
            self.trt.MatrixOperation.NONE,
            v,
            self.trt.MatrixOperation.NONE,
        ).get_output(0)
        merge = self.network.add_shuffle(ctx)
        merge.first_transpose = (1, 0, 2)
        merge.reshape_dims = (-1, self.cfg.hidden_size)
        out = self.linear(merge.get_output(0), f"{prefix}.output.dense")
        return self.layer_norm(self.add(hidden, out), f"{prefix}.output.LayerNorm")

    def build_outputs(self):
        trt = self.trt
        input_ids = self.network.add_input("input_ids", trt.int32, (-1,))
        input_shape_ids = self.network.add_input("input_shape_ids", trt.int32, (-1,))
        input_pron_ids = self.network.add_input("input_pronunciation_ids", trt.int32, (-1,))
        attention_mask = self.network.add_input("attention_mask", trt.int32, (-1,))
        has_aux_ids = self.network.add_input("has_aux_ids", trt.int32, (1,))

        keep = self.network.add_cast(attention_mask, trt.bool).get_output(0)
        mask_shuf = self.network.add_shuffle(keep)
        mask_shuf.reshape_dims = (1, 1, -1)
        key_mask = mask_shuf.get_output(0)

        hidden = self.embeddings(input_ids, input_shape_ids, input_pron_ids, has_aux_ids)
        for idx in range(self.cfg.num_hidden_layers):
            attn = self.self_attention(hidden, key_mask, idx)
            layer_prefix = f"roc_bert.encoder.layer.{idx}"
            inter = self.exact_gelu(self.linear(attn, f"{layer_prefix}.intermediate.dense"))
            ffn = self.linear(inter, f"{layer_prefix}.output.dense")
            hidden = self.layer_norm(self.add(attn, ffn), f"{layer_prefix}.output.LayerNorm")

        cls_row = self.network.add_slice(
            hidden,
            start=(0, 0),
            shape=(1, self.cfg.hidden_size),
            stride=(1, 1),
        ).get_output(0)
        pooled = self.network.add_activation(
            self.linear(cls_row, "roc_bert.pooler.dense"),
            trt.ActivationType.TANH,
        ).get_output(0)

        mlm_hidden = self.layer_norm(
            self.exact_gelu(self.linear(hidden, "cls.predictions.transform.dense")),
            "cls.predictions.transform.LayerNorm",
        )
        logits = self.linear(
            mlm_hidden,
            "cls.predictions.decoder",
            weight_override=self.weights["cls.predictions.decoder.weight"],
            bias_key="cls.predictions.decoder.bias",
        )

        logits = self.cast(logits, trt.float32)
        hidden = self.cast(hidden, trt.float32)
        pooled = self.cast(pooled, trt.float32)
        logits.name = "prediction_logits"
        hidden.name = "last_hidden_state"
        pooled.name = "pooler_output"
        self.network.mark_output(logits)
        self.network.mark_output(hidden)
        self.network.mark_output(pooled)


def _verify_serialized_plan(
    trt_mod,
    logger,
    plan_bytes: bytes,
    cfg: RoCBertConfig,
    max_sequence_length: int,
) -> None:
    """Verify the serialized TensorRT plan honors the runtime I/O contract at both endpoints."""
    runtime = trt_mod.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    if engine is None or engine.num_optimization_profiles != 1 or engine.num_io_tensors != 8:
        raise ValueError("Serialized RoCBert TensorRT plan violated expected I/O tensor count")

    dynamic_inputs = (
        "input_ids",
        "input_shape_ids",
        "input_pronunciation_ids",
        "attention_mask",
    )
    for name in dynamic_inputs:
        if (
            engine.get_tensor_mode(name) != trt_mod.TensorIOMode.INPUT
            or engine.get_tensor_dtype(name) != trt_mod.int32
            or tuple(engine.get_tensor_shape(name)) != (-1,)
            or tuple(engine.get_tensor_profile_shape(name, 0)[0]) != (1,)
            or tuple(engine.get_tensor_profile_shape(name, 0)[2]) != (max_sequence_length,)
        ):
            raise ValueError(f"Serialized RoCBert TensorRT plan has invalid dynamic input {name}")

    if (
        engine.get_tensor_mode("has_aux_ids") != trt_mod.TensorIOMode.INPUT
        or engine.get_tensor_dtype("has_aux_ids") != trt_mod.int32
        or tuple(engine.get_tensor_shape("has_aux_ids")) != (1,)
    ):
        raise ValueError("Serialized RoCBert TensorRT plan has invalid has_aux_ids input")

    expected_outputs = {
        "prediction_logits": (-1, cfg.vocab_size),
        "last_hidden_state": (-1, cfg.hidden_size),
        "pooler_output": (1, cfg.hidden_size),
    }
    for name, want_shape in expected_outputs.items():
        if (
            engine.get_tensor_mode(name) != trt_mod.TensorIOMode.OUTPUT
            or engine.get_tensor_dtype(name) != trt_mod.float32
            or tuple(engine.get_tensor_shape(name)) != want_shape
        ):
            raise ValueError(f"Serialized RoCBert TensorRT plan has invalid output {name}")

    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create execution context while verifying RoCBert plan")
    for length in (1, max_sequence_length):
        for name in dynamic_inputs:
            context.set_input_shape(name, (length,))
        if (
            tuple(context.get_tensor_shape("prediction_logits")) != (length, cfg.vocab_size)
            or tuple(context.get_tensor_shape("last_hidden_state")) != (length, cfg.hidden_size)
            or tuple(context.get_tensor_shape("pooler_output")) != (1, cfg.hidden_size)
        ):
            raise ValueError(
                f"Serialized RoCBert TensorRT plan resolved wrong output shapes at length={length}"
            )


def build_engine(
    cfg: RoCBertConfig,
    weights: dict[str, np.ndarray],
    *,
    max_sequence_length: int,
    precision: str = "fp32",
    verbose: bool = False,
) -> bytes:
    """Serialize a strongly typed fp16 or FP32 TensorRT plan with TF32 disabled."""
    import tensorrt as trt

    if precision not in PRECISIONS:
        raise ValueError(f"roc_bert builds precision {PRECISIONS}, got {precision!r}")
    cfg.validate_profile_volumes(max_sequence_length)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_cfg = builder.create_builder_config()
    builder_cfg.builder_optimization_level = 3
    builder_cfg.clear_flag(trt.BuilderFlag.TF32)

    graph = _GraphBuilder(trt, network, cfg, weights, precision)
    graph.build_outputs()

    profile = builder.create_optimization_profile()
    opt_len = min(_OPT_SEQUENCE_LENGTH, max_sequence_length)
    for name in ("input_ids", "input_shape_ids", "input_pronunciation_ids", "attention_mask"):
        profile.set_shape(name, (1,), (opt_len,), (max_sequence_length,))
    builder_cfg.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, builder_cfg)
    del graph
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the RoCBert engine")
    plan_bytes = bytes(plan)
    _verify_serialized_plan(trt, logger, plan_bytes, cfg, max_sequence_length)
    return plan_bytes
