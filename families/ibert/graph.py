# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT network builder for IBertForMaskedLM (quant_mode=false)."""

from __future__ import annotations

import math

import numpy as np

from .config import IBertConfig


class IBertGraphBuilder:
    """Build a strongly typed FP32 or FP16 TensorRT network for IBertForMaskedLM.

    In FP16 mode the weights, embeddings, residual stream, projections, attention, GELU and
    the masked-language-model head run in float16. Every LayerNorm takes its statistics in
    float32, and the head adds its bias in float32, so the logits leave the engine as
    float32 like the FP32 engine.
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
        self.dtype = trt_module.float16 if self.is_fp16 else trt_module.float32
        self.np_dtype = np.float16 if self.is_fp16 else np.float32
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

    def _linear(self, tensor, prefix: str):
        x = self._cast(tensor, self.dtype)
        weight = self._const(self.weights[f"{prefix}.weight"], dtype=self.np_dtype)
        bias = self._const(self.weights[f"{prefix}.bias"].reshape(1, -1), dtype=self.np_dtype)
        return self._sum(self._matmul(x, weight, transpose_right=True), bias)

    def _layer_norm(self, tensor, prefix: str):
        # Mean, variance, epsilon addition, rsqrt and affine always run in FP32; the result
        # returns to the network precision.
        x = self._cast(tensor, self.trt.float32)
        scale = self._const(self.weights[f"{prefix}.weight"].reshape(1, -1), dtype=np.float32)
        bias = self._const(self.weights[f"{prefix}.bias"].reshape(1, -1), dtype=np.float32)
        layer = self.network.add_normalization(x, scale, bias, 1 << 1)
        layer.epsilon = float(self.config.layer_norm_eps)
        return self._cast(layer.get_output(0), self.dtype)

    def _exact_gelu(self, tensor):
        # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))) (not the tanh approximation).
        if self.is_fp16:
            return self.network.add_activation(tensor, self.trt.ActivationType.GELU_ERF).get_output(0)
        x = self._cast(tensor, self.trt.float32)
        inv_sqrt2 = self._scalar(1.0 / math.sqrt(2.0), 2)
        erf = self.network.add_unary(self._prod(x, inv_sqrt2), self.trt.UnaryOperation.ERF).get_output(0)
        gate = self._sum(self._scalar(1.0, 2), erf)
        return self._prod(self._prod(x, self._scalar(0.5, 2)), gate)

    def _encoder_layer(self, hidden, key_mask, index: int):
        prefix = f"ibert.encoder.layer.{index}"
        heads = self.config.num_attention_heads
        head_dim = self.config.head_dim
        width = self.config.hidden_size

        qkv = []
        for proj in ("query", "key", "value"):
            projected = self._linear(hidden, f"{prefix}.attention.self.{proj}")
            split = self._shuffle(
                projected,
                (self.length, heads, head_dim),
                second_transpose=(1, 0, 2),
            )
            qkv.append(split)
        query, key, value = qkv

        # Scale query before Q @ K^T to keep the scores small.
        query_scaled = self._prod(
            query, self._scalar(1.0 / math.sqrt(head_dim), 3, dtype=self.np_dtype)
        )
        scores = self._matmul(query_scaled, key, transpose_right=True)
        masked_scores = self.network.add_select(
            key_mask, scores, self._scalar(float(np.finfo(self.np_dtype).min), 3, dtype=self.np_dtype)
        ).get_output(0)
        softmax = self.network.add_softmax(masked_scores)
        softmax.axes = 1 << 2
        context = self._matmul(softmax.get_output(0), value)
        merged = self._shuffle(context, (self.length, width), first_transpose=(1, 0, 2))

        attn_out = self._linear(merged, f"{prefix}.attention.output.dense")
        hidden = self._layer_norm(self._sum(hidden, attn_out), f"{prefix}.attention.output.LayerNorm")

        inter = self._exact_gelu(self._linear(hidden, f"{prefix}.intermediate.dense"))
        ff_out = self._linear(inter, f"{prefix}.output.dense")
        return self._layer_norm(self._sum(hidden, ff_out), f"{prefix}.output.LayerNorm")

    def build_logits(self):
        """Construct the full IBertForMaskedLM computation graph and return the logits tensor."""
        input_ids = self.network.add_input("input_ids", self.trt.int32, (self.length,))
        position_ids = self.network.add_input("position_ids", self.trt.int32, (self.length,))
        attention_mask = self.network.add_input("attention_mask", self.trt.int32, (self.length,))

        keep = self.network.add_cast(attention_mask, self.trt.bool).get_output(0)
        key_mask = self._shuffle(keep, (1, 1, self.length))

        word_table = self._const(self.weights["ibert.embeddings.word_embeddings.weight"], dtype=self.np_dtype)
        pos_table = self._const(self.weights["ibert.embeddings.position_embeddings.weight"], dtype=self.np_dtype)
        token_type_zero = self._const(
            self.weights["ibert.embeddings.token_type_embeddings.weight"][0:1], dtype=self.np_dtype
        )

        word_emb = self.network.add_gather(word_table, input_ids, 0).get_output(0)
        pos_emb = self.network.add_gather(pos_table, position_ids, 0).get_output(0)
        hidden = self._sum(self._sum(word_emb, token_type_zero), pos_emb)
        hidden = self._layer_norm(hidden, "ibert.embeddings.LayerNorm")

        for index in range(self.config.num_hidden_layers):
            hidden = self._encoder_layer(hidden, key_mask, index)

        # IBertLMHead: dense -> exact GELU -> LayerNorm -> decoder(weight, lm_head.bias).
        lm_hidden = self._exact_gelu(self._linear(hidden, "lm_head.dense"))
        lm_hidden = self._layer_norm(lm_hidden, "lm_head.layer_norm")

        decoder_weight_arr = self.weights["lm_head.decoder.weight"]
        if np.array_equal(decoder_weight_arr, self.weights["ibert.embeddings.word_embeddings.weight"]):
            decoder_weight = word_table
        else:
            decoder_weight = self._const(decoder_weight_arr, dtype=self.np_dtype)
        # The decoder bias is added in FP32, after the GEMM output is cast to FP32.
        decoder_bias = self._const(self.weights["lm_head.bias"].reshape(1, -1), dtype=np.float32)
        decoded = self._cast(self._matmul(lm_hidden, decoder_weight, transpose_right=True), self.trt.float32)
        logits = self._sum(decoded, decoder_bias)
        logits.name = "logits"
        return logits


# Tensors that stay FP32 constants in an FP16 engine: layer-norm affine and the decoder bias.
_FP32_SUFFIXES = ("LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
_FP32_TENSORS = frozenset({"lm_head.bias"})


def validate_fp16_weights(config: IBertConfig, weights: dict[str, np.ndarray]) -> None:
    """Reject weights that overflow float16 before an FP16 engine build.

    Every tensor except the layer-norm affine and the decoder bias becomes a float16 constant.
    """
    max_fp16 = float(np.finfo(np.float16).max)
    for key, arr in weights.items():
        if key in _FP32_TENSORS or key.endswith(_FP32_SUFFIXES):
            continue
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
