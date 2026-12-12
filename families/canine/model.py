# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the CANINE-C character encoder as a strongly typed fp16 or fp32 network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .quantization import (
    FORMATS,
    gemm_input_scales,
    load_activation_scales,
    quantize_fp8_weight,
    reject_quantized_checkpoint,
)
from .support import TASKS

_WIDTH = 768
_HEADS = 12
_INTERMEDIATE = 3072
_POSITIONS = 16384
_BUCKETS = 16384
_RATE = 4
_WINDOW = 128
_UPSAMPLE_KERNEL = 4
_MAX_LENGTH = 2048
_LAYERS = 12
_HASH_PRIMES = (31, 43, 59, 61, 73, 97, 103, 113)
_INPUTS = ("input_ids", "attention_mask", "molecule_indices")
_CONFIG = {
    "model_type": "canine",
    "architectures": ["CanineModel"],
    "hidden_size": _WIDTH,
    "num_attention_heads": _HEADS,
    "num_hidden_layers": _LAYERS,
    "intermediate_size": _INTERMEDIATE,
    "max_position_embeddings": _POSITIONS,
    "num_hash_buckets": _BUCKETS,
    "num_hash_functions": len(_HASH_PRIMES),
    "downsampling_rate": _RATE,
    "upsampling_kernel_size": _UPSAMPLE_KERNEL,
    "local_transformer_stride": _WINDOW,
    "type_vocab_size": 16,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-12,
    "bos_token_id": 0xE000,
    "eos_token_id": 0xE001,
    "pad_token_id": 0,
}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate CANINE configuration field: {key}")
        result[key] = value
    return result


def _read_config(model_dir: Path) -> None:
    config = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
    )
    if not isinstance(config, dict):
        raise ValueError("CANINE config.json must be an object")
    for key, expected in _CONFIG.items():
        value = config.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"CANINE-C requires {key}={expected!r}, got {value!r}")
    if config.get("position_embedding_type", "absolute") != "absolute":
        raise ValueError("CANINE-C requires absolute position embeddings")
    if (
        config.get("is_decoder", False) is not False
        or config.get("add_cross_attention", False) is not False
    ):
        raise ValueError("CANINE-C requires encoder-only attention")


# Graph precision -> NumPy type of the stored floating-point constants.
_WORK_TYPES = {"fp16": np.float16, "fp32": np.float32}


class _Graph:
    def __init__(self, trt, network, weights, precision="fp32", fp8_scales=None):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.ew = trt.ElementWiseOperation
        self.mm = trt.MatrixOperation
        self.dtype = _WORK_TYPES[precision]
        self.keep = []
        self.fp8_scales = fp8_scales or {}
        self.quantized_inputs = {}

    def read(self, key, shape):
        tensor = self.weights.get_slice(key)
        if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
            raise ValueError(f"CANINE weight {key} must be FP32 with shape {shape}")
        value = tensor[:]
        if not np.isfinite(value).all():
            raise ValueError(f"CANINE weight {key} must be finite")
        return value

    def constant(self, data):
        data = np.ascontiguousarray(data)
        if data.dtype == np.float32:
            data = data.astype(self.dtype)
        self.keep.append(data)
        return self.network.add_constant(data.shape, data).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def constant_fp32(self, data):
        data = np.ascontiguousarray(data, dtype=np.float32)
        self.keep.append(data)
        return self.network.add_constant(data.shape, data).get_output(0)

    def fp8_input(self, x, scale):
        """Quantize -> Dequantize of a GEMM input; projections of one input share it."""
        key = (x.name, scale)
        if key not in self.quantized_inputs:
            value = self.constant_fp32([scale])
            quantized = self.network.add_quantize(x, value, self.trt.DataType.FP8).get_output(0)
            self.quantized_inputs[key] = self.network.add_dequantize(
                quantized, value, self.trt.float16
            ).get_output(0)
        return self.quantized_inputs[key]

    def fp8_weight(self, value):
        """FP8 weight with one scale per output row, dequantized to fp16."""
        packed, scale = quantize_fp8_weight(value)
        self.keep.append(packed)
        stored = self.network.add_constant(
            packed.shape, self.trt.Weights(self.trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = self.network.add_dequantize(
            stored, self.constant_fp32(scale), self.trt.float16
        )
        dequantize.axis = 0
        return dequantize.get_output(0)

    def elementwise(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def reshape(self, tensor, shape):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, tensor, axes):
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = self.trt.Permutation(axes)
        return layer.get_output(0)

    def gather(self, table, indices):
        return self.network.add_gather(table, indices, 0).get_output(0)

    def prefix_like(self, tensor, like, start, size):
        layer = self.network.add_slice(tensor, start, size, (1,) * len(start))
        layer.set_input(2, self.network.add_shape(like).get_output(0))
        return layer.get_output(0)

    def linear(self, x, key, out_width):
        value = self.read(key + ".weight", (out_width, x.shape[-1]))
        scale = self.fp8_scales.get(key)
        if scale is None:
            weight = self.constant(value)
        else:
            weight = self.fp8_weight(value)
            x = self.fp8_input(x, scale)
        bias = self.constant(self.read(key + ".bias", (out_width,))[None, :])
        projected = self.network.add_matrix_multiply(x, self.mm.NONE, weight, self.mm.TRANSPOSE)
        return self.elementwise(projected.get_output(0), bias, self.ew.SUM)

    def activation(self, x, kind):
        return self.network.add_activation(x, kind).get_output(0)

    def norm(self, x, key):
        scale = self.constant(self.read(key + ".weight", (_WIDTH,))[None, :])
        bias = self.constant(self.read(key + ".bias", (_WIDTH,))[None, :])
        norm = self.network.add_normalization_v2(x, scale, bias, 1 << 1)
        norm.epsilon = _CONFIG["layer_norm_eps"]
        return norm.get_output(0)

    def convolve(self, x, key, kernel, stride, padding=(0, 0)):
        width = x.shape[-1]
        channels_first = self.transpose(x, (1, 0))
        nchw = self.reshape(channels_first, (1, width, 1, -1))
        weight = self.read(key + ".weight", (_WIDTH, width, kernel)).reshape(
            _WIDTH, width, 1, kernel
        )
        bias = self.read(key + ".bias", (_WIDTH,))
        weight, bias = (np.ascontiguousarray(value, dtype=self.dtype) for value in (weight, bias))
        self.keep += [weight, bias]
        layer = self.network.add_convolution_nd(nchw, _WIDTH, (1, kernel), weight, bias)
        layer.stride_nd = (1, stride)
        layer.pre_padding = (0, padding[0])
        layer.post_padding = (0, padding[1])
        return self.transpose(self.reshape(layer.get_output(0), (_WIDTH, -1)), (1, 0))

    def transformer(self, x, key, keep=None):
        head_dim = _WIDTH // _HEADS
        attention = key + ".attention"
        query, keys, values = [
            self.transpose(
                self.reshape(
                    self.linear(x, f"{attention}.self.{name}", _WIDTH), (-1, _HEADS, head_dim)
                ),
                (1, 0, 2),
            )
            for name in ("query", "key", "value")
        ]
        scale = self.constant(np.full((1, 1, 1), head_dim**-0.5, dtype=np.float32))
        query = self.elementwise(query, scale, self.ew.PROD)
        scores = self.network.add_matrix_multiply(query, self.mm.NONE, keys, self.mm.TRANSPOSE)
        logits = scores.get_output(0)
        if keep is not None:
            floor = self.constant(np.full((1, 1, 1), np.finfo(self.dtype).min, dtype=self.dtype))
            logits = self.network.add_select(keep, logits, floor).get_output(0)
        softmax = self.network.add_softmax(logits)
        softmax.axes = 1 << 2
        context = self.network.add_matrix_multiply(
            softmax.get_output(0), self.mm.NONE, values, self.mm.NONE
        )
        attention_rows = self.reshape(
            self.transpose(context.get_output(0), (1, 0, 2)), (-1, _WIDTH)
        )
        attention_out = self.linear(attention_rows, attention + ".output.dense", _WIDTH)
        x = self.norm(
            self.elementwise(x, attention_out, self.ew.SUM), attention + ".output.LayerNorm"
        )
        feed_forward = self.activation(
            self.linear(x, key + ".intermediate.dense", _INTERMEDIATE),
            self.trt.ActivationType.GELU_ERF,
        )
        output = self.linear(feed_forward, key + ".output.dense", _WIDTH)
        return self.norm(self.elementwise(x, output, self.ew.SUM), key + ".output.LayerNorm")


def _embedding(graph, ids, positions):
    # Modulo is expressed using a floor quotient with positive operands.
    g = graph
    one = g.constant(np.array([1], dtype=np.int32))
    bucket_count = g.constant(np.array([_BUCKETS], dtype=np.int32))
    codepoints = g.elementwise(ids, one, g.ew.SUM)
    shards = []
    for index, prime in enumerate(_HASH_PRIMES):
        product = g.elementwise(
            codepoints, g.constant(np.array([prime], dtype=np.int32)), g.ew.PROD
        )
        quotient = g.elementwise(product, bucket_count, g.ew.FLOOR_DIV)
        bucket = g.elementwise(product, g.elementwise(quotient, bucket_count, g.ew.PROD), g.ew.SUB)
        table = g.read(
            f"char_embeddings.HashBucketCodepointEmbedder_{index}.weight",
            (_BUCKETS, _WIDTH // len(_HASH_PRIMES)),
        )
        shards.append(g.gather(g.constant(table), bucket))

    chars = g.concat(shards, 1)
    type_zero = g.read("char_embeddings.token_type_embeddings.weight", (16, _WIDTH))[0:1]
    position_table = g.read("char_embeddings.char_position_embeddings.weight", (_BUCKETS, _WIDTH))
    chars = g.elementwise(chars, g.constant(type_zero), g.ew.SUM)
    chars = g.elementwise(chars, g.gather(g.constant(position_table), positions), g.ew.SUM)
    return g.norm(chars, "char_embeddings.LayerNorm")


def _encoder(g, ids, mask, repeats, max_length):
    positions = g.prefix_like(
        g.constant(np.arange(max_length, dtype=np.int32)), ids, (0,), (max_length,)
    )
    characters = _embedding(g, ids, positions)
    valid = g.network.add_cast(g.reshape(mask, (1, 1, -1)), g.trt.bool).get_output(0)
    groups = g.elementwise(
        positions, g.constant(np.array([_WINDOW], dtype=np.int32)), g.ew.FLOOR_DIV
    )
    same_window = g.elementwise(
        g.reshape(groups, (1, -1, 1)), g.reshape(groups, (1, 1, -1)), g.ew.EQUAL
    )
    local_keep = g.elementwise(valid, same_window, g.ew.AND)
    characters = g.transformer(characters, "initial_char_encoder.layer.0", local_keep)
    cls_index = g.constant(np.array([0], dtype=np.int32))
    cls = g.gather(characters, cls_index)
    down = g.convolve(characters, "chars_to_molecules.conv", _RATE, _RATE)
    down = g.activation(down, g.trt.ActivationType.GELU_ERF)
    # Add the CLS molecule and drop the last convolution row, retaining floor(S/r) rows.
    molecules = g.prefix_like(g.concat([cls, down], 0), down, (0, 0), (1, _WIDTH))
    molecules = g.norm(molecules, "chars_to_molecules.LayerNorm")
    # The runtime pads only requests shorter than one convolution window. Every
    # molecule has at least one real input position, so it is always attended.
    for index in range(_LAYERS):
        molecules = g.transformer(molecules, f"encoder.layer.{index}")
    pooled = g.activation(
        g.linear(g.gather(molecules, cls_index), "pooler.dense", _WIDTH), g.trt.ActivationType.TANH
    )
    expanded = g.gather(molecules, repeats)
    projection = g.convolve(
        g.concat([characters, expanded], 1), "projection.conv", _UPSAMPLE_KERNEL, 1, (1, 2)
    )
    projection = g.norm(
        g.activation(projection, g.trt.ActivationType.GELU_ERF), "projection.LayerNorm"
    )
    tokens = g.transformer(projection, "final_char_encoder.layer.0", valid)
    return tokens, pooled


def _build_engine(weights, max_length, verbose, precision="fp32", fp8_scales=None):
    """Serialize the plan. ``fp8_scales`` (fp16 only) maps a projection module name to its
    static FP8 input scale; those projections run as FP8 W8A8 (see ``quantization.py``)."""
    import tensorrt as trt

    if fp8_scales and precision != "fp16":
        raise ValueError("CANINE FP8 quantization requires precision fp16")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    profile = builder.create_optimization_profile()
    inputs = []
    for name in _INPUTS:
        inputs.append(network.add_input(name, trt.int32, (-1,)))
        profile.set_shape(name, (_RATE,), (min(_WINDOW, max_length),), (max_length,))
    config.add_optimization_profile(profile)
    graph = _Graph(trt, network, weights, precision, fp8_scales)
    # The fp16 graph returns float32 features, so the runtime contract is unchanged.
    outputs = [graph.cast(output, trt.float32) for output in _encoder(graph, *inputs, max_length)]
    for output, name, shape in zip(
        outputs, ("last_hidden_state", "pooler_output"), ((-1, _WIDTH), (1, _WIDTH)), strict=True
    ):
        if output.dtype != trt.float32 or tuple(output.shape) != shape:
            raise RuntimeError(f"CANINE graph produced unexpected {name} type or shape")
        output.name = name
        network.mark_output(output)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("CANINE engine build failed")
    return bytes(plan)


def build(request, writer):
    """Build one CANINE-C feature bundle."""
    if request.family != "canine" or request.task not in TASKS:
        raise ValueError("CANINE requires one of its two feature tasks")
    if request.backend != "trt" or request.precision not in _WORK_TYPES:
        raise ValueError("CANINE-C requires the trt backend and fp16 or fp32 precision")
    if request.fp32_layers:
        raise ValueError("CANINE-C does not support per-layer precision")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"canine quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and request.precision != "fp16":
        raise ValueError(f"canine quantization={quantization} requires precision fp16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("CANINE-C requires batch, tensor and context parallel sizes of one")
    if request.dynamic_kv_cache:
        raise NotImplementedError("canine does not support dynamic_kv_cache")
    if any(
        value is not None
        for value in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise ValueError(
            "CANINE-C supports only text feature requests without cache or speculation"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("canine does not support max_prefill_tokens")
    max_length = (
        request.max_sequence_length if request.max_sequence_length is not None else _MAX_LENGTH
    )
    if type(max_length) is not int or not _RATE <= max_length <= _MAX_LENGTH:
        raise ValueError(f"CANINE-C sequence length must be between {_RATE} and {_MAX_LENGTH}")

    from safetensors import safe_open

    model_dir = Path(request.model_dir)
    _read_config(model_dir)
    with safe_open(model_dir / "model.safetensors", framework="np") as weights:
        reject_quantized_checkpoint(
            json.loads((model_dir / "config.json").read_text(encoding="utf-8")),
            model_dir,
            weights.keys(),
        )
        fp8_scales = None
        if quantization is not None:
            fp8_scales = gemm_input_scales(load_activation_scales())
        plan = _build_engine(weights, max_length, request.verbose, request.precision, fp8_scales)
    writer.set_header(family="canine", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
