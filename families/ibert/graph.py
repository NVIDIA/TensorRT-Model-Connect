# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT network builder for IBertForMaskedLM (quant_mode=false)."""

from __future__ import annotations

import math

import numpy as np

from .config import IBertConfig


class IBertGraphBuilder:
    """Build a strongly typed FP32 or FP16 TensorRT network for IBertForMaskedLM.

    In FP16 mode, encoder linear projection weights are stored in FP16 and cast to
    FP32 for FP32 GEMM accumulation (preventing FP16 reduction overflow and rounding
    drift), while embeddings, residual sums, LayerNorm statistics, scaled dot-product
    attention, exact GELU (erf), and the LM head stay in FP32.
    """

    def __init__(
        self,
        trt_module,
        network,
        config: IBertConfig,
        weights: dict[str, np.ndarray],
        sequence_length: int,
        precision: str,
    ) -> None:
        self.trt = trt_module
        self.network = network
        self.config = config
        self.weights = weights
        self.length = sequence_length
        self.precision = precision
        self.is_fp16 = precision == "fp16"
        self._constants: list[np.ndarray] = []

    def _const(self, array: np.ndarray, *, dtype=np.float32):
        arr = np.ascontiguousarray(array, dtype=dtype)
        if not np.isfinite(arr).all():
            raise ValueError(f"I-BERT constant overflows target dtype {dtype}")
        self._constants.append(arr)
        return self.network.add_constant(arr.shape, arr).get_output(0)

    def _scalar(self, value: float, rank: int, *, dtype=np.float32):
        shape = (1,) * rank
        return self._const(np.full(shape, value, dtype=dtype), dtype=dtype)

    def _cast(self, tensor, trt_dtype):
        if tensor.dtype == trt_dtype:
            return tensor
        return self.network.add_cast(tensor, trt_dtype).get_output(0)

    def _elem(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def _sum(self, left, right):
        return self._elem(left, right, self.trt.ElementWiseOperation.SUM)

    def _prod(self, left, right):
        return self._elem(left, right, self.trt.ElementWiseOperation.PROD)

    def _matmul(self, left, right, *, transpose_right: bool = False):
        op = self.trt.MatrixOperation
        right_op = op.TRANSPOSE if transpose_right else op.NONE
        return self.network.add_matrix_multiply(left, op.NONE, right, right_op).get_output(0)

    def _shuffle(self, tensor, shape: tuple[int, ...], *, first_transpose=None, second_transpose=None):
        layer = self.network.add_shuffle(tensor)
        if first_transpose is not None:
            layer.first_transpose = first_transpose
        layer.reshape_dims = shape
        if second_transpose is not None:
            layer.second_transpose = second_transpose
        return layer.get_output(0)

    def _linear(self, tensor, prefix: str, *, force_fp32: bool = False):
        use_fp16 = self.is_fp16 and not force_fp32
        x = self._cast(tensor, self.trt.float32)
        raw_weight = self.weights[f"{prefix}.weight"]
        if use_fp16:
            # Store encoder projection weights in FP16 with a per-row FP32 scale so small
            # weights (below FP16 subnormal range) do not underflow to zero, then accumulate
            # the GEMM and bias in FP32 to prevent FP16 reduction overflow and rounding drift.
            row_max = np.max(np.abs(raw_weight), axis=1, keepdims=True).astype(np.float32)
            min_pos = np.float32(np.finfo(np.float32).tiny)
            row_scale = np.where(
                row_max > np.float32(0.0),
                np.maximum(row_max / np.float32(32768.0), min_pos),
                np.float32(1.0),
            )
            scaled_w = (raw_weight / row_scale).astype(np.float16)
            weight_fp16 = self._const(scaled_w, dtype=np.float16)
            scale_fp32 = self._const(row_scale, dtype=np.float32)
            weight = self._prod(self._cast(weight_fp16, self.trt.float32), scale_fp32)
        else:
            weight = self._const(raw_weight, dtype=np.float32)
        bias = self._const(self.weights[f"{prefix}.bias"].reshape(1, -1), dtype=np.float32)
        return self._sum(self._matmul(x, weight, transpose_right=True), bias)

    def _layer_norm(self, tensor, prefix: str):
        # Always compute mean, variance, epsilon addition, rsqrt and affine in FP32.
        x = self._cast(tensor, self.trt.float32)
        scale = self._const(self.weights[f"{prefix}.weight"].reshape(1, -1), dtype=np.float32)
        bias = self._const(self.weights[f"{prefix}.bias"].reshape(1, -1), dtype=np.float32)
        layer = self.network.add_normalization(x, scale, bias, 1 << 1)
        layer.epsilon = float(self.config.layer_norm_eps)
        return layer.get_output(0)

    def _exact_gelu(self, tensor):
        # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), always in FP32.
        x = self._cast(tensor, self.trt.float32)
        inv_sqrt2 = self._scalar(1.0 / math.sqrt(2.0), 2)
        erf = self.network.add_unary(self._prod(x, inv_sqrt2), self.trt.UnaryOperation.ERF).get_output(0)
        gate = self._sum(self._scalar(1.0, 2), erf)
        return self._prod(self._prod(x, self._scalar(0.5, 2)), gate)

    def _encoder_layer(self, hidden_fp32, key_mask, index: int):
        prefix = f"ibert.encoder.layer.{index}"
        heads = self.config.num_attention_heads
        head_dim = self.config.head_dim
        width = self.config.hidden_size

        qkv = []
        for proj in ("query", "key", "value"):
            projected = self._linear(hidden_fp32, f"{prefix}.attention.self.{proj}")
            projected_fp32 = self._cast(projected, self.trt.float32)
            split = self._shuffle(
                projected_fp32,
                (self.length, heads, head_dim),
                second_transpose=(1, 0, 2),
            )
            qkv.append(split)
        query, key, value = qkv

        # Scale query before Q @ K^T in FP32 to prevent overflow.
        query_scaled = self._prod(query, self._scalar(1.0 / math.sqrt(head_dim), 3))
        scores = self._matmul(query_scaled, key, transpose_right=True)
        masked_scores = self.network.add_select(
            key_mask, scores, self._scalar(float(np.finfo(np.float32).min), 3)
        ).get_output(0)
        softmax = self.network.add_softmax(masked_scores)
        softmax.axes = 1 << 2
        context = self._matmul(softmax.get_output(0), value)
        merged = self._shuffle(context, (self.length, width), first_transpose=(1, 0, 2))

        attn_out = self._cast(self._linear(merged, f"{prefix}.attention.output.dense"), self.trt.float32)
        hidden = self._layer_norm(self._sum(hidden_fp32, attn_out), f"{prefix}.attention.output.LayerNorm")

        inter = self._exact_gelu(self._linear(hidden, f"{prefix}.intermediate.dense"))
        ff_out = self._cast(self._linear(inter, f"{prefix}.output.dense"), self.trt.float32)
        return self._layer_norm(self._sum(hidden, ff_out), f"{prefix}.output.LayerNorm")

    def build_logits(self):
        """Construct the full IBertForMaskedLM computation graph and return the logits tensor."""
        input_ids = self.network.add_input("input_ids", self.trt.int32, (self.length,))
        position_ids = self.network.add_input("position_ids", self.trt.int32, (self.length,))
        attention_mask = self.network.add_input("attention_mask", self.trt.int32, (self.length,))

        keep = self.network.add_cast(attention_mask, self.trt.bool).get_output(0)
        key_mask = self._shuffle(keep, (1, 1, self.length))

        word_table = self._const(self.weights["ibert.embeddings.word_embeddings.weight"], dtype=np.float32)
        pos_table = self._const(self.weights["ibert.embeddings.position_embeddings.weight"], dtype=np.float32)
        token_type_zero = self._const(
            self.weights["ibert.embeddings.token_type_embeddings.weight"][0:1], dtype=np.float32
        )

        word_emb = self.network.add_gather(word_table, input_ids, 0).get_output(0)
        pos_emb = self.network.add_gather(pos_table, position_ids, 0).get_output(0)
        hidden = self._sum(self._sum(word_emb, token_type_zero), pos_emb)
        hidden = self._layer_norm(hidden, "ibert.embeddings.LayerNorm")

        for index in range(self.config.num_hidden_layers):
            hidden = self._encoder_layer(hidden, key_mask, index)

        # IBertLMHead: dense -> exact GELU -> LayerNorm -> decoder(weight, lm_head.bias), all FP32.
        lm_hidden = self._exact_gelu(self._linear(hidden, "lm_head.dense", force_fp32=True))
        lm_hidden = self._layer_norm(lm_hidden, "lm_head.layer_norm")

        decoder_weight_arr = self.weights["lm_head.decoder.weight"]
        if np.array_equal(decoder_weight_arr, self.weights["ibert.embeddings.word_embeddings.weight"]):
            decoder_weight = word_table
        else:
            decoder_weight = self._const(decoder_weight_arr, dtype=np.float32)
        decoder_bias = self._const(self.weights["lm_head.bias"].reshape(1, -1), dtype=np.float32)
        logits = self._sum(self._matmul(lm_hidden, decoder_weight, transpose_right=True), decoder_bias)
        logits.name = "logits"
        return logits


def validate_fp16_weights(config: IBertConfig, weights: dict[str, np.ndarray]) -> None:
    """Reject encoder projection weights that overflow float16 before engine build."""
    max_fp16 = float(np.finfo(np.float16).max)
    for index in range(config.num_hidden_layers):
        prefix = f"ibert.encoder.layer.{index}"
        for sub in (
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ):
            key = f"{prefix}.{sub}.weight"
            arr = weights[key]
            if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > max_fp16:
                raise ValueError(f"I-BERT weight {key!r} overflows target dtype float16")


def build_engine(
    config: IBertConfig,
    weights: dict[str, np.ndarray],
    sequence_length: int,
    precision: str,
    *,
    verbose: bool = False,
) -> bytes:
    """Compile and serialize one TensorRT engine for IBertForMaskedLM."""
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Unsupported I-BERT precision: {precision!r}")
    if precision == "fp16":
        validate_fp16_weights(config, weights)

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)

    graph = IBertGraphBuilder(trt, network, config, weights, sequence_length, precision)
    logits = graph.build_logits()
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to serialize the I-BERT ({precision}) engine")
    return bytes(plan)
