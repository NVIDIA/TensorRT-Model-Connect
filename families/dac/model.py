# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure TensorRT DAC encoder, residual vector quantizer and waveform decoder."""

import json
import math
from pathlib import Path
import uuid

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt


class Graph:
    """DAC encode or decode network.

    ``precision`` sets the type of the encoder and decoder convolutions and Snake
    activations (``fp32`` or ``fp16``). The residual vector quantizer, its projections and
    the engine input and output stay float32 in both precisions.
    """

    def __init__(self, network, weights, config, debug, precision="fp32"):
        self.n, self.w, self.c, self.debug = network, weights, config, debug
        self.storage = []
        self.work = trt.float16 if precision == "fp16" else trt.float32

    def weight(self, name, dtype=np.float32):
        if name not in self.w:
            raise ValueError(f"dac checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"dac checkpoint contains nonfinite {name} in {np.dtype(dtype).name}")
        self.storage.append(value)
        return value

    @staticmethod
    def numpy_type(x):
        return np.float16 if x.dtype == trt.float16 else np.float32

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def constant(self, value, dtype=None):
        """A constant of ``value`` in ``dtype`` (default: the type of ``value``)."""
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def binary(self, a, b, op):
        if not isinstance(b, trt.ITensor):
            b = self.constant(np.full((1,) * len(a.shape), b, self.numpy_type(a)))
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.DIV)

    def reshape(self, value, shape, transpose=None):
        layer = self.n.add_shuffle(value)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def output(self, value, name):
        """Mark ``value`` as an output; half-precision values leave as FP32."""
        value = self.n.add_identity(value).get_output(0)
        if value.dtype in (trt.float16, trt.bfloat16):
            value = self.cast(value, trt.float32)
        value.name = name
        self.n.mark_output(value)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def conv(self, x, name, stride=1, padding=0, dilation=1, deconv=False):
        """Convolution in the type of ``x``."""
        dtype = self.numpy_type(x)
        w = self.weight(name + ".weight", dtype)
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(
            x,
            w.shape[1] if deconv else w.shape[0],
            (w.shape[-1], 1),
            trt.Weights(w[..., None]),
            trt.Weights(self.weight(name + ".bias", dtype)),
        )
        layer.stride_nd = (stride, 1)
        layer.padding_nd = (padding, 0)
        if not deconv:
            layer.dilation_nd = (dilation, 1)
        return layer.get_output(0)

    def snake(self, x, name):
        alpha = self.constant(self.weight(name + ".alpha", self.numpy_type(x))[..., None])
        sine = self.n.add_unary(self.mul(x, alpha), trt.UnaryOperation.SIN).get_output(0)
        reciprocal = self.n.add_unary(self.add(alpha, 1e-9), trt.UnaryOperation.RECIP).get_output(0)
        return self.add(x, self.mul(reciprocal, self.mul(sine, sine)))

    def residual(self, x, name, dilation):
        y = self.conv(
            self.snake(x, name + ".snake1"),
            name + ".conv1",
            padding=3 * dilation,
            dilation=dilation,
        )
        y = self.conv(self.snake(y, name + ".snake2"), name + ".conv2")
        return self.add(x, y)

    def block(self, x, name, stride, decoder):
        if decoder:
            x = self.conv(
                self.snake(x, name + ".snake1"),
                name + ".conv_t1",
                stride,
                math.ceil(stride / 2),
                deconv=True,
            )
        for i, dilation in enumerate((1, 3, 9), 1):
            x = self.residual(x, name + f".res_unit{i}", dilation)
        if not decoder:
            x = self.conv(
                self.snake(x, name + ".snake1"), name + ".conv1", stride, math.ceil(stride / 2)
            )
        return x

    def normalize(self, x):
        norm = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.SUM, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        norm = self.n.add_unary(norm, trt.UnaryOperation.SQRT).get_output(0)
        norm = self.binary(norm, 1e-12, trt.ElementWiseOperation.MAX)
        return self.div(x, norm)

    def code_vectors(self, indices, name):
        table = self.constant(self.weight(name + ".codebook.weight"))
        vectors = self.n.add_gather(table, indices, 0).get_output(0)
        vectors = self.reshape(vectors, (1, -1, self.c["codebook_dim"]), (0, 2, 1))
        return self.reshape(vectors, (1, self.c["codebook_dim"], -1, 1))

    def encode(self):
        x = self.n.add_input("input_values", trt.float32, (1, 1, -1, 1))
        x = self.conv(self.cast(x, self.work), "encoder.conv1", padding=3)
        for i, stride in enumerate(self.c["downsampling_ratios"]):
            x = self.block(x, f"encoder.block.{i}", stride, False)
            if self.debug:
                self.output(self.reshape(x, (1, x.shape[1], -1)), f"encoder_{i}")
        x = self.conv(self.snake(x, "encoder.snake1"), "encoder.conv2", padding=1)
        x = self.cast(x, trt.float32)
        if self.debug:
            self.output(self.reshape(x, (1, self.c["hidden_size"], -1)), "encoder_hidden")
        codes = []
        for i in range(self.c["n_codebooks"]):
            p = f"quantizer.quantizers.{i}"
            projected = self.conv(x, p + ".in_proj")
            if self.debug:
                self.output(
                    self.reshape(projected, (1, self.c["codebook_dim"], -1)), f"projected_{i}"
                )
            encodings = self.reshape(projected, (1, self.c["codebook_dim"], -1), (0, 2, 1))
            encodings = self.normalize(encodings)
            table = self.normalize(self.constant(self.weight(p + ".codebook.weight")[None]))
            dot = self.n.add_matrix_multiply(
                encodings, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            query_norm = self.n.add_reduce(
                self.mul(encodings, encodings), trt.ReduceOperation.SUM, 4, True
            ).get_output(0)
            table_norm = self.n.add_reduce(
                self.mul(table, table), trt.ReduceOperation.SUM, 4, True
            ).get_output(0)
            table_norm = self.reshape(table_norm, (1, 1, self.c["codebook_size"]))
            # Preserve the upstream expression and its order, including the
            # positive normalized codebook norm in the maximum-score form.
            score = self.add(self.mul(self.sub(query_norm, self.mul(dot, 2)), -1), table_norm)
            maximum = self.n.add_topk(score, trt.TopKOperation.MAX, 1, 4)
            indices = maximum.get_output(1)
            codes.append(self.reshape(indices, (1, 1, -1)))
            vectors = self.code_vectors(indices, p)
            # Upstream retains this straight-through arithmetic in eval mode.
            vectors = self.add(projected, self.sub(vectors, projected))
            contribution = self.conv(vectors, p + ".out_proj")
            x = self.sub(x, contribution)
        self.output(self.cat(codes, 1), "audio_codes")

    def decode(self):
        codes = self.n.add_input("audio_codes", trt.int32, (1, self.c["n_codebooks"], -1))
        quantized = None
        for i in range(self.c["n_codebooks"]):
            indices = self.n.add_gather(codes, self.constant([i], np.int32), 1).get_output(0)
            vectors = self.code_vectors(indices, f"quantizer.quantizers.{i}")
            vectors = self.conv(vectors, f"quantizer.quantizers.{i}.out_proj")
            quantized = vectors if quantized is None else self.add(quantized, vectors)
        if self.debug:
            self.output(self.reshape(quantized, (1, self.c["hidden_size"], -1)), "quantized")
        x = self.conv(self.cast(quantized, self.work), "decoder.conv1", padding=3)
        for i, stride in enumerate(self.c["upsampling_ratios"]):
            x = self.block(x, f"decoder.block.{i}", stride, True)
            if self.debug:
                self.output(self.reshape(x, (1, x.shape[1], -1)), f"decoder_{i}")
        x = self.conv(self.snake(x, "decoder.snake1"), "decoder.conv2", padding=3)
        x = self.n.add_activation(self.cast(x, trt.float32), trt.ActivationType.TANH).get_output(0)
        self.output(self.reshape(x, (1, -1)), "audio_values")


def compile_engine(
    weights, config, max_samples, mode, verbose=False, debug=False, precision="fp32"
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, config, debug, precision)
    hop = math.prod(config["downsampling_ratios"])
    profile = builder.create_optimization_profile()
    if mode == "encode":
        graph.encode()
        profile.set_shape(
            "input_values",
            (1, 1, hop, 1),
            (1, 1, min(max_samples, 8 * hop), 1),
            (1, 1, max_samples, 1),
        )
    elif mode == "decode":
        graph.decode()
        profile.set_shape(
            "audio_codes",
            (1, config["n_codebooks"], 1),
            (1, config["n_codebooks"], min(max_samples // hop, 8)),
            (1, config["n_codebooks"], max_samples // hop),
        )
    else:
        raise ValueError("dac unknown engine")
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"dac {mode} TensorRT build failed")
    return bytes(plan)


def validate(config, processor):
    if config["model_type"] != "dac" or config["sampling_rate"] != 44100:
        raise ValueError("dac supports the 44100 Hz checkpoint")
    if config["n_codebooks"] != 9 or config["codebook_size"] != 1024 or config["codebook_dim"] != 8:
        raise ValueError("dac unsupported codebook geometry")
    if config["downsampling_ratios"] != [2, 4, 8, 8] or config["upsampling_ratios"] != [8, 8, 4, 2]:
        raise ValueError("dac unsupported sampling topology")
    expected = {
        "feature_size": 1,
        "hop_length": 512,
        "padding_side": "right",
        "padding_value": 0.0,
        "sampling_rate": 44100,
    }
    if any(processor.get(k) != v for k, v in expected.items()):
        raise ValueError("dac unsupported audio preprocessing")


# fp16 (the default) runs the encoder and decoder convolutions in float16; fp32 runs every
# layer in float32. The quantizer stays float32 in both.
PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("dac does not support dynamic_kv_cache")
    precision = str(request.precision).lower()
    if (
        request.task != "audio_codec"
        or request.backend not in {"trt", "trt_rtx"}
        or precision not in PRECISIONS
    ):
        raise ValueError("dac supports fp16 or FP32 audio_codec on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("dac supports batch one without parallel sharding")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("dac does not support quantization, mixed precision or MTP")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dac does not support max_prefill_tokens")
    if (
        request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("dac does not support text, image or video profiles")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    validate(config, processor)
    weights = load_file(root / "model.safetensors")
    writer.set_header(family="dac", task=request.task, backend=request.backend)
    for mode in ("encode", "decode"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(weights, config, 65536, mode, request.verbose, precision=precision),
        )
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "sample_rate": 44100,
            "channels": 1,
            "codebooks": 9,
            "codebook_size": 1024,
            "hop_length": 512,
            "max_samples": 65536,
            # Tokens belong to this pair of plans, never to an unverified
            # upstream revision label. Copies of the bundle retain this ID.
            "codec_id": f"dac-44khz-{precision}:bundle-v1:" + uuid.uuid4().hex,
        },
    )
