# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an fp16 or fp32 TensorRT encoder and tied-vocabulary projection.

The encoder and the vocabulary projection run in fp16 (default) or fp32. The integer inputs and
the float32 ``logits`` output keep their types at both precisions; the layer norms take their
statistics in float32.
"""

from __future__ import annotations

import math

import numpy as np

from .checkpoint import load_config, load_weights

# Numpy storage type of the work-precision constants per build precision.
PRECISIONS = {"fp16": np.float16, "fp32": np.float32}
QUANTIZATIONS = ("none", "fp8")


class _Encoder:
    def __init__(self, trt, network, config, weights, length, precision="fp16", quant=None):
        self.trt = trt
        self.network = network
        self.config = config
        self.weights = weights
        self.length = length
        self.work_numpy = PRECISIONS[precision]
        self.work = trt.float16 if precision == "fp16" else trt.float32
        self.quant = quant

    def constant(self, values, rank=0, dtype=None):
        """A constant in the work precision (or numpy type ``dtype``)."""
        array = np.asarray(values, dtype=self.work_numpy if dtype is None else dtype)
        shape = (1,) * max(0, rank - array.ndim) + array.shape
        array = np.ascontiguousarray(array.reshape(shape))
        return self.network.add_constant(shape, array).get_output(0)

    def cast(self, source, dtype):
        return source if source.dtype == dtype else self.network.add_cast(source, dtype).get_output(0)

    def operation(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.operation(left, right, self.trt.ElementWiseOperation.SUM)

    def multiply(self, left, right):
        return self.operation(left, right, self.trt.ElementWiseOperation.PROD)

    def matmul(self, left, right, *, transpose=False):
        operation = self.trt.MatrixOperation
        flags = operation.TRANSPOSE if transpose else operation.NONE
        return self.network.add_matrix_multiply(left, operation.NONE, right, flags).get_output(0)

    def project(self, source, name, *, weight=None):
        fp8_matmul = self.quant.matmul(name) if self.quant is not None else None
        if fp8_matmul is not None:
            projected = fp8_matmul(self.network, source)
        else:
            if weight is None:
                weight = self.constant(self.weights[f"{name}.weight"])
            projected = self.matmul(source, weight, transpose=True)
        return self.add(projected, self.constant(self.weights[f"{name}.bias"], 2))

    def normalize(self, source, name):
        """Layer norm with float32 statistics; the output has the work type."""
        trt = self.trt
        operations = trt.ElementWiseOperation
        source = self.cast(source, trt.float32)
        mean = self.network.add_reduce(source, trt.ReduceOperation.AVG, 2, True).get_output(0)
        centered = self.operation(source, mean, operations.SUB)
        variance = self.network.add_reduce(
            self.multiply(centered, centered), trt.ReduceOperation.AVG, 2, True
        ).get_output(0)
        stabilized = self.add(variance, self.constant(self.config.epsilon, 2, np.float32))
        denominator = self.network.add_unary(stabilized, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.operation(centered, denominator, operations.DIV)
        weight = self.constant(self.weights[f"{name}.weight"], 2, np.float32)
        scaled = self.multiply(normalized, weight)
        bias = self.constant(self.weights[f"{name}.bias"], 2, np.float32)
        return self.cast(self.add(scaled, bias), self.work)

    def gelu(self, source):
        argument = self.multiply(source, self.constant(1 / math.sqrt(2), 2))
        erf = self.network.add_unary(argument, self.trt.UnaryOperation.ERF).get_output(0)
        gate = self.add(self.constant(1.0, 2), erf)
        return self.multiply(self.multiply(source, self.constant(0.5, 2)), gate)

    def reshape(self, source, shape):
        layer = self.network.add_shuffle(source)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def attention(self, hidden, key_mask, index):
        root = f"transformer.attentions.{index}"
        head_width = self.config.width // self.config.heads
        projections = []
        for name in ("q_lin", "k_lin", "v_lin"):
            linear = self.project(hidden, f"{root}.{name}")
            split = self.network.add_shuffle(linear)
            split.reshape_dims = (self.length, self.config.heads, head_width)
            split.second_transpose = (1, 0, 2)
            projections.append(split.get_output(0))
        query, key, value = projections
        query = self.multiply(query, self.constant(1 / math.sqrt(head_width), 3))
        scores = self.matmul(query, key, transpose=True)
        masked_scores = self.network.add_select(
            key_mask, scores, self.constant(np.finfo(self.work_numpy).min, 3)
        ).get_output(0)
        probabilities = self.network.add_softmax(masked_scores)
        probabilities.axes = 1 << 2
        context = self.matmul(probabilities.get_output(0), value)
        join = self.network.add_shuffle(context)
        join.first_transpose = (1, 0, 2)
        join.reshape_dims = (self.length, self.config.width)
        return self.project(join.get_output(0), f"{root}.out_lin")

    def logits(self):
        ids = self.network.add_input("input_ids", self.trt.int32, (self.length,))
        mask = self.network.add_input("attention_mask", self.trt.int32, (self.length,))
        keep = self.network.add_cast(mask, self.trt.bool).get_output(0)
        key_mask = self.reshape(keep, (1, 1, self.length))
        row_mask = self.reshape(keep, (self.length, 1))
        zero = self.constant(0.0, 2)

        def clear_padding(tensor):
            return self.network.add_select(row_mask, tensor, zero).get_output(0)

        table = self.constant(self.weights["transformer.embeddings.weight"])
        embedded = self.network.add_gather(table, ids, 0).get_output(0)
        positions = self.constant(self.weights["transformer.position_embeddings.weight"][:self.length])
        hidden = self.normalize(self.add(embedded, positions), "transformer.layer_norm_emb")
        hidden = clear_padding(hidden)
        for index in range(self.config.layers):
            attention = self.attention(hidden, key_mask, index)
            hidden = self.normalize(self.add(hidden, attention), f"transformer.layer_norm1.{index}")
            root = f"transformer.ffns.{index}"
            intermediate = self.gelu(self.project(hidden, f"{root}.lin1"))
            ff_output = self.project(intermediate, f"{root}.lin2")
            hidden = self.normalize(self.add(hidden, ff_output), f"transformer.layer_norm2.{index}")
            hidden = clear_padding(hidden)
        logits = self.project(hidden, "pred_layer.proj", weight=table)
        return self.cast(logits, self.trt.float32)


def build_engine(config, weights, length, verbose, precision="fp16", quant=None):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan inspector show that the projections run as FP8 GEMMs.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    logits = _Encoder(trt, network, config, weights, length, precision, quant).logits()
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the FlauBERT engine")
    return bytes(plan)


def build(request, writer):
    """Build one single-GPU, single-sequence FlauBERT bundle."""
    if request.task != "masked_text_to_token_scores" or request.backend != "trt":
        raise ValueError("FlauBERT requires masked_text_to_token_scores and the TensorRT backend")
    quantization = request.quantization or "none"
    if request.precision not in PRECISIONS or quantization not in QUANTIZATIONS or request.fp32_layers:
        raise ValueError("FlauBERT supports fp16 or fp32 with quantization none or fp8")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("FlauBERT supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("flaubert does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("FlauBERT does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("flaubert does not support max_prefill_tokens")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames)):
        raise ValueError("FlauBERT takes a token sequence")
    config = load_config(request.model_dir)
    length = request.max_sequence_length
    if length is None:
        length = config.positions
    if type(length) is not int or not 2 <= length <= config.positions:
        raise ValueError(f"FlauBERT sequence length must be in [2, {config.positions}]")
    weights = load_weights(request.model_dir, config)
    quant = None
    if quantization == "fp8":
        from .quantization import quantize_flaubert

        quant = quantize_flaubert(weights, config, quantization)
    plan = build_engine(config, weights, length, request.verbose, request.precision, quant)
    writer.set_header(family="flaubert", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {"sequence_length": length, "vocab_size": config.vocab,
         "pad_token_id": config.pad_id, "mask_token_id": config.mask_id},
    )
