# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pretrained BigBird encoder and its masked-token prediction head."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .config import MAX_SEQUENCE, read_config
from .quantization import (
    FORMATS,
    gemm_input_scales,
    load_activation_scales,
    quantize_fp8_weight,
    reject_quantized_checkpoint,
)


_TASK = "text_prediction_positions_to_token_scores"


def validate_tied_decoder(state):
    import torch

    for name, tied_name in (
        ("bert.embeddings.word_embeddings.weight", "cls.predictions.decoder.weight"),
        ("cls.predictions.bias", "cls.predictions.decoder.bias"),
    ):
        source = state.get(name)
        target = state.get(tied_name, source)
        if (
            not isinstance(source, torch.Tensor)
            or not isinstance(target, torch.Tensor)
            or source.dtype != target.dtype
            or not torch.equal(source, target)
        ):
            raise ValueError(f"BigBird decoder tensor {tied_name} must match {name}")


# Graph precision -> NumPy type of the stored constants.
_WORK_TYPES = {"fp16": np.float16, "fp32": np.float32}


class Graph:
    def __init__(self, trt, network, state, precision="fp32", fp8_scales=None):
        self.trt = trt
        self.net = network
        self.state = state
        self.constants = []
        self.fp8_scales = fp8_scales or {}
        self.quantized_inputs = {}
        self.dtype = _WORK_TYPES[precision]
        self.work = trt.float16 if precision == "fp16" else trt.float32

    def constant(self, value):
        value = np.ascontiguousarray(value, dtype=self.dtype)
        self.constants.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def constant_fp32(self, value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        self.constants.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def checkpoint_tensor(self, name, shape):
        import torch

        value = self.state.get(name)
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
            raise ValueError(f"Expected BigBird weight {name} with shape {shape}")
        value = value.detach().float().numpy()
        if not np.isfinite(value).all():
            raise ValueError(f"BigBird weight {name} contains non-finite values")
        return value

    def fp8_input(self, inp, scale):
        """Quantize -> Dequantize of a GEMM input; projections of one input share it."""
        key = (inp.name, scale)
        if key not in self.quantized_inputs:
            value = self.constant_fp32([scale])
            quantized = self.net.add_quantize(inp, value, self.trt.DataType.FP8).get_output(0)
            self.quantized_inputs[key] = self.net.add_dequantize(
                quantized, value, self.work
            ).get_output(0)
        return self.quantized_inputs[key]

    def fp8_weight(self, name, shape):
        """FP8 weight with one scale per output row, dequantized to the graph precision."""
        packed, scale = quantize_fp8_weight(self.checkpoint_tensor(name, shape))
        self.constants.append(packed)
        stored = self.net.add_constant(
            packed.shape, self.trt.Weights(self.trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = self.net.add_dequantize(stored, self.constant_fp32(scale), self.work)
        dequantize.axis = 0
        return dequantize.get_output(0)

    def weight(self, name, shape):
        return self.constant(self.checkpoint_tensor(name, shape))

    def sum(self, left, right):
        return self.net.add_elementwise(
            left, right, self.trt.ElementWiseOperation.SUM
        ).get_output(0)

    def product(self, left, right):
        return self.net.add_elementwise(
            left, right, self.trt.ElementWiseOperation.PROD
        ).get_output(0)

    def reshape(self, tensor, shape, *, before=None, after=None):
        layer = self.net.add_shuffle(tensor)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def matmul(self, left, right, *, transpose_right=False):
        op = self.trt.MatrixOperation
        return self.net.add_matrix_multiply(
            left, op.NONE, right, op.TRANSPOSE if transpose_right else op.NONE
        ).get_output(0)

    def table(self, name, size, width, indices):
        return self.net.add_gather(self.weight(name, (size, width)), indices, 0).get_output(0)

    def linear(self, inp, name, out_width):
        scale = self.fp8_scales.get(name.removeprefix("bert.encoder."))
        if scale is None:
            weight = self.weight(name + ".weight", (out_width, inp.shape[-1]))
        else:
            weight = self.fp8_weight(name + ".weight", (out_width, inp.shape[-1]))
            inp = self.fp8_input(inp, scale)
        bias = self.reshape(self.weight(name + ".bias", (out_width,)), (1, out_width))
        return self.sum(self.matmul(inp, weight, transpose_right=True), bias)

    def norm(self, inp, name, epsilon):
        width = inp.shape[-1]
        scale = self.reshape(self.weight(name + ".weight", (width,)), (1, width))
        shift = self.reshape(self.weight(name + ".bias", (width,)), (1, width))
        layer = self.net.add_normalization(inp, scale, shift, 1 << 1)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def gelu(self, tensor):
        # Transformers gelu_new: x / 2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))).
        def scalar(value):
            return self.constant([[value]])

        cube = self.product(self.product(tensor, tensor), tensor)
        arg = self.product(
            self.sum(tensor, self.product(cube, scalar(0.044715))),
            scalar(math.sqrt(2 / math.pi)),
        )
        tanh = self.net.add_activation(arg, self.trt.ActivationType.TANH).get_output(0)
        return self.product(self.product(tensor, scalar(0.5)), self.sum(tanh, scalar(1.0)))

    def encoder_layer(self, hidden, bias, index, config):
        prefix = f"bert.encoder.layer.{index}"
        width = config["hidden_size"]
        heads = config["num_attention_heads"]
        head_width = width // heads
        eps = config["layer_norm_eps"]
        q, k, v = (
            self.reshape(
                self.linear(hidden, f"{prefix}.attention.self.{projection}", width),
                (-1, heads, head_width),
                after=(1, 0, 2),
            )
            for projection in ("query", "key", "value")
        )
        # The products, softmax and reductions run in the graph precision.
        q = self.product(q, self.constant([[[1 / math.sqrt(head_width)]]]))
        scores = self.sum(self.matmul(q, k, transpose_right=True), bias)
        softmax = self.net.add_softmax(scores)
        softmax.axes = 1 << 2
        context = self.reshape(
            self.matmul(softmax.get_output(0), v), (-1, width), before=(1, 0, 2)
        )
        projected = self.linear(context, prefix + ".attention.output.dense", width)
        hidden = self.norm(
            self.sum(hidden, projected), prefix + ".attention.output.LayerNorm", eps
        )
        intermediate = self.gelu(
            self.linear(hidden, prefix + ".intermediate.dense", config["intermediate_size"])
        )
        return self.norm(
            self.sum(hidden, self.linear(intermediate, prefix + ".output.dense", width)),
            prefix + ".output.LayerNorm",
            eps,
        )


def build_engine(state, config, limit, verbose, precision="fp32", fp8_scales=None):
    """Serialize the plan. ``fp8_scales`` (fp16 only) maps ``layer.N.<projection>`` to the
    static FP8 input scale of each projection that runs as FP8 W8A8 (``quantization.py``)."""
    import tensorrt as trt

    if fp8_scales and precision != "fp16":
        raise ValueError("BigBird FP8 quantization requires precision fp16")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    profile = builder.create_optimization_profile()
    opt = min(128, limit)
    for name in ("input_ids", "position_ids", "segment_ids", "prediction_positions"):
        profile.set_shape(name, (1,), (opt if name != "prediction_positions" else 1,), (limit,))
    profile.set_shape("attention_bias", (1, 1, 1), (1, opt, opt), (1, limit, limit))
    if settings.add_optimization_profile(profile) < 0:
        raise RuntimeError("Could not add the BigBird sequence profile")

    input_ids = network.add_input("input_ids", trt.int32, (-1,))
    position_ids = network.add_input("position_ids", trt.int32, (-1,))
    segment_ids = network.add_input("segment_ids", trt.int32, (-1,))
    positions = network.add_input("prediction_positions", trt.int32, (-1,))
    attention = network.add_input("attention_bias", trt.float32, (1, -1, -1))
    graph = Graph(trt, network, state, precision, fp8_scales)
    # The bias holds only 0, log(4) and -inf, which fp16 keeps; the logits stay float32.
    attention = graph.cast(attention, graph.work)
    width = config["hidden_size"]
    vocab = config["vocab_size"]
    word_name = "bert.embeddings.word_embeddings.weight"
    words = graph.weight(word_name, (vocab, width))
    hidden = network.add_gather(words, input_ids, 0).get_output(0)
    hidden = graph.sum(hidden, graph.table(
        "bert.embeddings.token_type_embeddings.weight", config["type_vocab_size"],
        width, segment_ids,
    ))
    hidden = graph.sum(hidden, graph.table(
        "bert.embeddings.position_embeddings.weight", config["max_position_embeddings"],
        width, position_ids,
    ))
    hidden = graph.norm(hidden, "bert.embeddings.LayerNorm", config["layer_norm_eps"])

    for index in range(config["num_hidden_layers"]):
        hidden = graph.encoder_layer(hidden, attention, index, config)

    hidden = network.add_gather(hidden, positions, 0).get_output(0)
    prefix = "cls.predictions"
    hidden = graph.gelu(graph.linear(hidden, prefix + ".transform.dense", width))
    hidden = graph.norm(hidden, prefix + ".transform.LayerNorm", config["layer_norm_eps"])
    bias = graph.reshape(graph.weight(prefix + ".bias", (vocab,)), (1, vocab))
    logits = graph.sum(graph.matmul(hidden, words, transpose_right=True), bias)
    logits = graph.cast(logits, trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("BigBird TensorRT engine build failed")
    return plan


def build(request, writer):
    """Build the family bundle from the checkpoint selected by the public builder."""
    import torch

    if request.task != _TASK or request.backend != "trt":
        raise ValueError("BigBird requires the prediction positions Task and TensorRT")
    if request.precision not in _WORK_TYPES:
        raise ValueError(f"BigBird builds fp16 or fp32, got {request.precision!r}")
    if (request.max_batch_size != 1 or request.tensor_parallel_size != 1
            or request.context_parallel_size != 1):
        raise ValueError("BigBird supports one input on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("big_bird does not support dynamic_kv_cache")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"big_bird quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and request.precision != "fp16":
        raise ValueError(f"big_bird quantization={quantization} requires precision fp16")
    if (request.fp32_layers
            or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None
            or request.video_num_frames is not None):
        raise ValueError("Unsupported BigBird build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("big_bird does not support max_prefill_tokens")

    root = Path(request.model_dir)
    config = read_config(root)
    limit = MAX_SEQUENCE if request.max_sequence_length is None else request.max_sequence_length
    if type(limit) is not int or not 1 <= limit <= MAX_SEQUENCE:
        raise ValueError("BigBird maximum sequence length must be between 1 and 4096")
    state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("BigBird expects a PyTorch state dictionary")
    validate_tied_decoder(state)
    reject_quantized_checkpoint(config, root, state)
    fp8_scales = None
    if quantization is not None:
        fp8_scales = gemm_input_scales(config, load_activation_scales(config))
    writer.set_header(family="big_bird", task=request.task, backend=request.backend)
    plan = build_engine(state, config, limit, request.verbose, request.precision, fp8_scales)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_bytes("runtime.json", json.dumps({"max_sequence_length": limit}).encode("utf-8"))
