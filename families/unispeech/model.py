# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the UniSpeech Large waveform encoder.

The graph computes in fp16 (the default) or fp32. In fp16 every layer norm takes its
statistics and affine term in fp32; the engine still reads the fp32 waveform and
writes fp32 frame features at both precisions.
"""

import json

import numpy as np
import tensorrt as trt
import torch


MIN_SAMPLES = 400
MAX_SAMPLES = 32000
CONV_CHANNELS = 512
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)
LAYERS = 24
WIDTH = 1024
HEADS = 16
POS_GROUPS = 16
POS_KERNEL = 128
EPSILON = 1e-5
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def _check_checkpoint(model_dir):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    expected = {
        "model_type": "unispeech",
        "architectures": ["UniSpeechForPreTraining"],
        "hidden_size": WIDTH,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "intermediate_size": 4096,
        "conv_dim": [CONV_CHANNELS] * len(CONV_KERNELS),
        "conv_kernel": list(CONV_KERNELS),
        "conv_stride": list(CONV_STRIDES),
        "conv_bias": True,
        "do_stable_layer_norm": True,
        "feat_extract_norm": "layer",
        "feat_extract_activation": "gelu",
        "hidden_act": "gelu",
        "num_conv_pos_embeddings": POS_KERNEL,
        "num_conv_pos_embedding_groups": POS_GROUPS,
        "layer_norm_eps": EPSILON,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"unsupported UniSpeech checkpoint field {field}")
    processor = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    if processor.get("sampling_rate") != 16000 or processor.get("do_normalize") is not True:
        raise ValueError("UniSpeech requires 16 kHz waveform normalization")


class _Graph:
    def __init__(self, network, weights, precision="fp32", quant=None):
        self.network = network
        self.quant = quant
        self.weights = weights
        self.work_type, self.numpy_type = PRECISIONS[precision]
        # TensorRT references these arrays until the engine build completes.
        self._weight_buffers: list[np.ndarray] = []

    def weight(self, name):
        return self.weights["unispeech." + name]

    def constant(self, values, shape, dtype=None):
        dtype = self.numpy_type if dtype is None else dtype
        data = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(shape))
        self._weight_buffers.append(data)
        return self.network.add_constant(shape, data).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def binary(self, left, right, operation):
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def gelu(self, x):
        return self.network.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)

    def linear(self, x, name, short=None):
        weight = self.weight(name + ".weight")
        bias = self.weight(name + ".bias")
        if self.quant is not None and self.quant.should_quantize(short):
            result = self.quant.matmul(self.network, x, weight, short)
        else:
            matrix = self.constant(weight, weight.shape)
            result = self.network.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        return self.add(result, self.constant(bias, (1, bias.size)))

    def norm(self, x, name, axis, output_type=None):
        # Statistics and affine term in fp32; the result returns to the work type.
        weight = self.weight(name + ".weight")
        bias = self.weight(name + ".bias")
        shape = tuple(weight.size if index == axis else 1 for index in range(len(x.shape)))
        layer = self.network.add_normalization(
            self.cast(x, trt.float32),
            self.constant(weight, shape, np.float32),
            self.constant(bias, shape, np.float32),
            1 << axis,
        )
        layer.epsilon = EPSILON
        return self.cast(layer.get_output(0), output_type or self.work_type)

    def conv(self, x, kernel, bias, *, stride=1, padding=0, groups=1):
        kernel_weights = np.ascontiguousarray(kernel[:, :, None, :], dtype=self.numpy_type)
        bias = np.ascontiguousarray(bias, dtype=self.numpy_type)
        self._weight_buffers.extend((kernel_weights, bias))
        layer = self.network.add_convolution_nd(
            x,
            kernel.shape[0],
            (1, kernel.shape[-1]),
            kernel_weights,
            bias,
        )
        layer.stride_nd = (1, stride)
        layer.padding_nd = (0, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def rows(self, x, width):
        layer = self.network.add_shuffle(x)
        layer.first_transpose = (0, 3, 1, 2)
        layer.reshape_dims = (-1, width)
        return layer.get_output(0)

    def frontend(self, x):
        x = self.cast(x, self.work_type)
        for i, stride in enumerate(CONV_STRIDES):
            name = f"feature_extractor.conv_layers.{i}"
            x = self.conv(
                x,
                self.weight(name + ".conv.weight"),
                self.weight(name + ".conv.bias"),
                stride=stride,
            )
            x = self.gelu(self.norm(x, name + ".layer_norm", 1))
        x = self.rows(x, CONV_CHANNELS)
        x = self.norm(x, "feature_projection.layer_norm", 1)
        return self.linear(x, "feature_projection.projection")

    def positional(self, x):
        channels = self.network.add_shuffle(x)
        channels.first_transpose = (1, 0)
        channels.reshape_dims = (1, WIDTH, 1, -1)
        source = channels.get_output(0)

        name = "encoder.pos_conv_embed.conv"
        v = self.weight(name + ".weight_v").astype(np.float64)
        scale = self.weight(name + ".weight_g") / np.linalg.norm(v, axis=(0, 1), keepdims=True)
        kernel = (scale * v).astype(np.float32)
        positions = self.conv(
            source, kernel, self.weight(name + ".bias"), padding=POS_KERNEL // 2, groups=POS_GROUPS
        )
        # An even positional kernel adds one frame. The reference drops the tail.
        trim = self.network.add_slice(positions, (0, 0, 0, 0), (1, WIDTH, 1, 1), (1, 1, 1, 1))
        trim.set_input(2, self.network.add_shape(source).get_output(0))
        return self.add(x, self.rows(self.gelu(trim.get_output(0)), WIDTH))

    def attention(self, x, name, short):
        head_dim = WIDTH // HEADS

        def project(stem):
            layer = self.network.add_shuffle(
                self.linear(x, name + "." + stem, f"{short}.{stem[0]}")
            )
            layer.reshape_dims = (-1, HEADS, head_dim)
            layer.second_transpose = (1, 0, 2)
            return layer.get_output(0)

        query = self.binary(
            project("q_proj"),
            self.constant(head_dim**-0.5, (1, 1, 1)),
            trt.ElementWiseOperation.PROD,
        )
        scores = self.network.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, project("k_proj"), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        value = self.network.add_matrix_multiply(
            softmax.get_output(0),
            trt.MatrixOperation.NONE,
            project("v_proj"),
            trt.MatrixOperation.NONE,
        ).get_output(0)

        layer = self.network.add_shuffle(value)
        layer.first_transpose = (1, 0, 2)
        layer.reshape_dims = (-1, WIDTH)
        return self.linear(layer.get_output(0), name + ".out_proj", f"{short}.o")

    def encoder(self, x):
        x = self.positional(x)
        for i in range(LAYERS):
            name = f"encoder.layers.{i}"
            short = f"layer.{i}"
            attended = self.attention(
                self.norm(x, name + ".layer_norm", 1), name + ".attention", short
            )
            x = self.add(x, attended)
            hidden = self.norm(x, name + ".final_layer_norm", 1)
            hidden = self.linear(hidden, name + ".feed_forward.intermediate_dense", short + ".fc1")
            hidden = self.linear(
                self.gelu(hidden), name + ".feed_forward.output_dense", short + ".fc2"
            )
            x = self.add(x, hidden)
        return self.norm(x, "encoder.layer_norm", 1, trt.float32)


def load_weights(model_dir):
    state = torch.load(
        model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    return {
        name: value.numpy()
        for name, value in state.items()
        if name.startswith(("unispeech.feature_", "unispeech.encoder."))
    }


def build_engine(weights, precision="fp32", verbose=False, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)
    audio = network.add_input("waveform", trt.float32, (1, 1, 1, -1))
    profile = builder.create_optimization_profile()
    profile.set_shape("waveform", (1, 1, 1, MIN_SAMPLES), (1, 1, 1, 16000), (1, 1, 1, MAX_SAMPLES))
    config.add_optimization_profile(profile)

    graph = _Graph(network, weights, precision, quant)
    features = graph.encoder(graph.frontend(audio))
    features.name = "features"
    network.mark_output(features)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("UniSpeech audio feature engine build failed")
    return plan


def build(request, writer):
    precision = str(request.precision).lower()
    if request.dynamic_kv_cache:
        raise NotImplementedError("unispeech does not support dynamic_kv_cache")
    if (
        (request.task, request.backend) != ("audio_features", "trt")
        or precision not in PRECISIONS
        or (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size)
        != (1, 1, 1)
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("UniSpeech supports single-GPU, batch-one fp16 or fp32 audio features")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(
            f"unispeech supports quantization fp8 or none, not {quantization}"
        )
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("unispeech quantization=fp8 builds on the fp16 graph")
    _check_checkpoint(request.model_dir)
    weights = load_weights(request.model_dir)
    quant = None
    if quantization is not None:
        from . import quantization as quantization_module

        quantization_module.refuse_quantized_checkpoint(request.model_dir)
        quant = quantization_module.quant_context(weights, quantization, LAYERS)
    plan = build_engine(weights, precision, bool(request.verbose), quant)
    writer.set_header(family="unispeech", task=request.task, backend=request.backend)
    writer.add_bytes("features.plan", memoryview(plan))
