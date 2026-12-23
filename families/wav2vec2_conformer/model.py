# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rotary Wav2Vec2 Conformer with dynamic, unpadded mono audio and CTC logits.

The graph computes in fp16 (default) or fp32. In fp16 every normalization takes its
statistics and affine term in fp32, and the engine still reads fp32 audio and writes
fp32 logits, so the runtime and the bundle format are the same for both precisions.
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

from . import quantization as quantization_module

PREFIX = "wav2vec2_conformer."
SAMPLE_RATE = 16000
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def geometry(config):
    if config.get("model_type") != "wav2vec2-conformer":
        raise ValueError("wav2vec2_conformer requires model_type=wav2vec2-conformer")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size",
                "max_source_positions", "conv_depthwise_kernel_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"wav2vec2_conformer requires positive integer {key}")
    width, heads = config["hidden_size"], config["num_attention_heads"]
    if width % heads or (width // heads) % 2:
        raise ValueError("wav2vec2_conformer requires an even head width dividing hidden_size")
    if config.get("position_embeddings_type") != "rotary" or config.get("feat_extract_norm") != "layer":
        raise NotImplementedError("wav2vec2_conformer requires rotary positions and layer-normalized features")
    if config.get("feat_extract_activation") != "gelu" or config.get("hidden_act") not in ("swish", "silu"):
        raise NotImplementedError("wav2vec2_conformer requires feature GELU and encoder SiLU")
    if config.get("add_adapter", False):
        raise NotImplementedError("wav2vec2_conformer does not support an output adapter")
    if config["conv_depthwise_kernel_size"] % 2 != 1:
        raise ValueError("wav2vec2_conformer requires an odd depthwise kernel")
    dimensions = [config.get(key, ()) for key in ("conv_dim", "conv_kernel", "conv_stride")]
    if not dimensions[0] or len({len(value) for value in dimensions}) != 1 or any(
        type(value) is not int or value <= 0 for values in dimensions for value in values
    ):
        raise ValueError("wav2vec2_conformer requires aligned positive convolution dimensions")
    if config.get("num_feat_extract_layers", len(dimensions[0])) != len(dimensions[0]):
        raise ValueError("wav2vec2_conformer feature layer count disagrees with convolution dimensions")
    if not 0 <= config.get("pad_token_id", -1) < config["vocab_size"]:
        raise ValueError("wav2vec2_conformer requires a valid CTC blank ID")
    return width


def sample_bounds(config, frames):
    receptive, stride = 1, 1
    for kernel, step in zip(config["conv_kernel"], config["conv_stride"]):
        receptive += (kernel - 1) * stride
        stride *= step
    return receptive, receptive + (frames - 1) * stride


def feature_length(config, samples):
    for kernel, stride in zip(config["conv_kernel"], config["conv_stride"]):
        samples = (samples - kernel) // stride + 1
    return samples


def required_shapes(config):
    width = geometry(config)
    shapes = {}

    def norm(name, size):
        for component in ("weight", "bias"):
            shapes[PREFIX + name + "." + component] = (size,)

    def linear(name, output, source, bias=True, kernel=None):
        shapes[PREFIX + name + ".weight"] = (output, source) + (() if kernel is None else (kernel,))
        if bias:
            shapes[PREFIX + name + ".bias"] = (output,)

    previous = 1
    for index, (channels, kernel) in enumerate(zip(config["conv_dim"], config["conv_kernel"])):
        name = f"feature_extractor.conv_layers.{index}"
        linear(name + ".conv", channels, previous, config.get("conv_bias", False), kernel)
        norm(name + ".layer_norm", channels)
        previous = channels
    norm("feature_projection.layer_norm", previous)
    linear("feature_projection.projection", width, previous)
    norm("encoder.layer_norm", width)
    for layer in range(config["num_hidden_layers"]):
        prefix = f"encoder.layers.{layer}."
        for name in ("ffn1_layer_norm", "self_attn_layer_norm", "ffn2_layer_norm", "final_layer_norm",
                     "conv_module.layer_norm"):
            norm(prefix + name, width)
        for name in ("ffn1", "ffn2"):
            linear(prefix + name + ".intermediate_dense", config["intermediate_size"], width)
            linear(prefix + name + ".output_dense", width, config["intermediate_size"])
        for name in ("linear_q", "linear_k", "linear_v", "linear_out"):
            linear(prefix + "self_attn." + name, width, width)
        linear(prefix + "conv_module.pointwise_conv1", 2 * width, width, False, 1)
        linear(prefix + "conv_module.depthwise_conv", width, 1, False, config["conv_depthwise_kernel_size"])
        linear(prefix + "conv_module.pointwise_conv2", width, width, False, 1)
        norm(prefix + "conv_module.batch_norm", width)
        for name in ("running_mean", "running_var"):
            shapes[PREFIX + prefix + "conv_module.batch_norm." + name] = (width,)
    shapes["lm_head.weight"] = (config["vocab_size"], width)
    shapes["lm_head.bias"] = (config["vocab_size"],)
    shapes[PREFIX + "encoder.embed_positions.inv_freq"] = (width // config["num_attention_heads"] // 2,)
    return shapes


def load_weights(root, config):
    shapes = required_shapes(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {}
        for name, shape in shapes.items():
            if name not in source.keys() or tuple(source.get_slice(name).get_shape()) != shape:
                raise ValueError(f"wav2vec2_conformer missing or invalid checkpoint tensor: {name}, expected {shape}")
            weights[name] = source.get_tensor(name).astype(np.float32)
    return weights


class Graph:
    def __init__(self, network, config, weights, frames, precision="fp32", quant=None):
        self.n, self.c, self.w, self.quant = network, config, weights, quant
        self.width, self.frames = geometry(config), frames
        self.dtype, self.numpy_dtype = PRECISIONS[precision]
        self.half = precision == "fp16"
        self.constants = []

    def constant(self, value, dtype=None):
        """Constant in ``dtype``; floating constants default to the compute type."""
        value = np.ascontiguousarray(value, dtype=self.numpy_dtype if dtype is None else dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def length(self, x):
        shape = self.n.add_shape(x).get_output(0)
        length = self.n.add_gather(shape, self.constant([0], np.int32), 0).get_output(0)
        return self.n.add_cast(length, trt.int32).get_output(0)

    def slice(self, x, start, tail, length=None):
        layer = self.n.add_slice(x, start, (1, *tail), (1,) * (len(tail) + 1))
        size = self.n.add_concatenation([self.length(x) if length is None else length,
                                         self.constant(tail, np.int32)])
        size.axis = 0
        layer.set_input(2, size.get_output(0))
        return layer.get_output(0)

    def linear(self, x, name, short=None):
        weight = self.w[name + ".weight"]
        # Kernel-one convolutions are pointwise affine maps over the channels.
        weight = weight.reshape(weight.shape[:2])
        if self.quant is not None and self.quant.should_quantize(short):
            x = self.quant.matmul(self.n, x, weight, short)
        else:
            x = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE, self.constant(weight.T),
                                          trt.MatrixOperation.NONE).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name, epsilon=1e-5):
        # fp16 graphs take the statistics and the affine term in fp32.
        source = x.dtype
        layer = self.n.add_normalization(self.cast(x, trt.float32),
                                        self.constant(self.w[name + ".weight"].reshape(1, -1), np.float32),
                                        self.constant(self.w[name + ".bias"].reshape(1, -1), np.float32), 1 << 1)
        layer.epsilon = epsilon
        return self.cast(layer.get_output(0), source)

    def to_conv(self, x, width):
        return self.reshape(x, (1, -1, width, 1), (0, 2, 3, 1))

    def from_conv(self, x, width):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = (0, 3, 1, 2)
        layer.reshape_dims = (-1, width)
        return layer.get_output(0)

    def conv(self, x, name, stride=1, padding=0, groups=1):
        weight = self.w[name + ".weight"]
        weight = np.ascontiguousarray(weight[:, :, None, :], dtype=self.numpy_dtype)
        bias = self.w.get(name + ".bias")
        self.constants.append(weight)
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=self.numpy_dtype)
            self.constants.append(bias)
        layer = self.n.add_convolution_nd(x, weight.shape[0], (1, weight.shape[-1]), trt.Weights(weight),
                                          trt.Weights() if bias is None else trt.Weights(bias))
        layer.stride_nd, layer.padding_nd, layer.num_groups = (1, stride), (0, padding), groups
        return layer.get_output(0)

    def silu(self, x):
        return self.binary(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0),
                           trt.ElementWiseOperation.PROD)

    def feed_forward(self, x, prefix, short):
        hidden = self.silu(self.linear(x, prefix + ".intermediate_dense", short + "_fc1"))
        return self.linear(hidden, prefix + ".output_dense", short + "_fc2")

    def convolution_module(self, x, prefix, short):
        x = self.linear(self.norm(x, prefix + ".layer_norm"), prefix + ".pointwise_conv1", short + ".pw1")
        up = self.slice(x, (0, 0), (self.width,))
        gate = self.slice(x, (0, self.width), (self.width,))
        x = self.binary(up, self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0),
                        trt.ElementWiseOperation.PROD)
        x = self.from_conv(self.conv(self.to_conv(x, self.width), prefix + ".depthwise_conv",
                                    padding=(self.c["conv_depthwise_kernel_size"] - 1) // 2,
                                    groups=self.width), self.width)
        bn = prefix + ".batch_norm"
        scale = self.w[bn + ".weight"] / np.sqrt(self.w[bn + ".running_var"] + np.float32(1e-5))
        offset = self.w[bn + ".bias"] - self.w[bn + ".running_mean"] * scale
        x = self.binary(self.binary(x, self.constant(scale[None]), trt.ElementWiseOperation.PROD),
                        self.constant(offset[None]))
        return self.linear(self.silu(x), prefix + ".pointwise_conv2", short + ".pw2")

    def rotary(self, x, cos, sin):
        heads, dim = self.c["num_attention_heads"], self.width // self.c["num_attention_heads"]
        x = self.reshape(x, (-1, heads, dim))
        first = self.slice(x, (0, 0, 0), (heads, dim // 2))
        second = self.slice(x, (0, 0, dim // 2), (heads, dim // 2))
        rotate = self.n.add_concatenation([self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0), first])
        rotate.axis = 2
        output = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                             self.binary(rotate.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.reshape(output, (-1, self.width))

    def attention(self, x, prefix, short, cos, sin):
        heads, dim = self.c["num_attention_heads"], self.width // self.c["num_attention_heads"]
        # The published model rotates hidden states before its query/key projections.
        rotated = self.rotary(x, cos, sin)
        query, key, value = [
            self.reshape(self.linear(source, prefix + "." + name, short + "." + stem), (-1, heads, dim), (1, 0, 2))
            for source, name, stem in ((rotated, "linear_q", "q"), (rotated, "linear_k", "k"), (x, "linear_v", "v"))
        ]
        if self.half:
            # Scale the fp16 query before the product so that long clips keep finite scores.
            query = self.binary(query, self.constant([[[dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key,
                                            trt.MatrixOperation.TRANSPOSE).get_output(0)
        if not self.half:
            scores = self.binary(scores, self.constant([[[dim ** 0.5]]]), trt.ElementWiseOperation.DIV)
        probabilities = self.n.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                             trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose, merged.reshape_dims = (1, 0, 2), (-1, self.width)
        return self.linear(merged.get_output(0), prefix + ".linear_out", short + ".o")

    def build(self):
        x = self.n.add_input("input_values", trt.float32, (-1,))
        # Match Wav2Vec2FeatureExtractor's population variance, without padding.
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, 1, True).get_output(0)
        centered = self.binary(x, mean, trt.ElementWiseOperation.SUB)
        variance = self.n.add_reduce(self.binary(centered, centered, trt.ElementWiseOperation.PROD),
                                     trt.ReduceOperation.AVG, 1, True).get_output(0)
        denominator = self.n.add_unary(self.binary(variance, self.constant([1e-7], np.float32)),
                                       trt.UnaryOperation.SQRT).get_output(0)
        x = self.binary(centered, denominator, trt.ElementWiseOperation.DIV)
        x = self.reshape(self.cast(x, self.dtype), (1, 1, 1, -1))
        for index, (channels, stride) in enumerate(zip(self.c["conv_dim"], self.c["conv_stride"])):
            prefix = PREFIX + f"feature_extractor.conv_layers.{index}"
            x = self.from_conv(self.conv(x, prefix + ".conv", stride=stride), channels)
            x = self.n.add_activation(self.norm(x, prefix + ".layer_norm"), trt.ActivationType.GELU_ERF).get_output(0)
            x = self.to_conv(x, channels)
        x = self.from_conv(x, self.c["conv_dim"][-1])
        x = self.linear(self.norm(x, PREFIX + "feature_projection.layer_norm", self.c["layer_norm_eps"]),
                        PREFIX + "feature_projection.projection")
        inverse = self.w[PREFIX + "encoder.embed_positions.inv_freq"]
        angles = np.arange(self.frames, dtype=np.float32)[:, None] * inverse[None, :]
        angles = np.concatenate([angles, angles], axis=-1)
        cos, sin = [self.reshape(self.slice(self.constant(function(angles)), (0, 0), (angles.shape[-1],),
                                           self.length(x)), (-1, 1, angles.shape[-1])) for function in (np.cos, np.sin)]
        # pos_conv_embed is stored by upstream but never called by this encoder.
        for layer in range(self.c["num_hidden_layers"]):
            prefix, short = PREFIX + f"encoder.layers.{layer}", f"layer.{layer}"
            branch = self.feed_forward(self.norm(x, prefix + ".ffn1_layer_norm"), prefix + ".ffn1", short + ".ffn1")
            x = self.binary(x, self.binary(branch, self.constant([[0.5]]), trt.ElementWiseOperation.PROD))
            x = self.binary(x, self.attention(self.norm(x, prefix + ".self_attn_layer_norm"),
                                              prefix + ".self_attn", short, cos, sin))
            x = self.binary(x, self.convolution_module(x, prefix + ".conv_module", short))
            branch = self.feed_forward(self.norm(x, prefix + ".ffn2_layer_norm"), prefix + ".ffn2", short + ".ffn2")
            x = self.norm(self.binary(x, self.binary(branch, self.constant([[0.5]]), trt.ElementWiseOperation.PROD)),
                          prefix + ".final_layer_norm")
        output = self.linear(self.norm(x, PREFIX + "encoder.layer_norm", self.c["layer_norm_eps"]), "lm_head")
        output = self.cast(output, trt.float32)
        output.name = "logits"
        self.n.mark_output(output)


def compile_engine(config, weights, frames, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, config, weights, frames, precision, quant)
    graph.build()
    minimum, maximum = sample_bounds(config, frames)
    profile = builder.create_optimization_profile()
    profile.set_shape("input_values", (minimum,), (min(128000, maximum),), (maximum,))
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("wav2vec2_conformer TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("wav2vec2_conformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("wav2vec2_conformer does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if request.task != "transcription" or precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("wav2vec2_conformer requires transcription, precision=fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"wav2vec2_conformer does not support {field}")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(f"wav2vec2_conformer supports quantization fp8 or none, not {quantization}")
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("wav2vec2_conformer quantization=fp8 builds on the fp16 graph")
    root = Path(request.model_dir)
    if quantization is not None:
        quantization_module.refuse_quantized_checkpoint(root)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    frames = request.max_sequence_length or min(1024, config["max_source_positions"])
    if not 1 <= frames <= config["max_source_positions"]:
        raise ValueError("wav2vec2_conformer frame capacity exceeds checkpoint positions")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if processor.get("sampling_rate") != SAMPLE_RATE or processor.get("feature_size") != 1 or not processor.get("do_normalize"):
        raise NotImplementedError("wav2vec2_conformer requires normalized mono 16000 Hz audio")
    tokenizer = json.loads((root / "tokenizer_config.json").read_text())
    if tokenizer.get("do_lower_case", False) or tokenizer.get("word_delimiter_token") != "|" or tokenizer.get("replace_word_delimiter_char", " ") != " ":
        raise NotImplementedError("wav2vec2_conformer requires an uppercase CTC vocabulary with a space delimiter")
    vocab = json.loads((root / "vocab.json").read_text())
    if len(vocab) != config["vocab_size"] or set(vocab.values()) != set(range(config["vocab_size"])):
        raise ValueError("wav2vec2_conformer vocabulary must cover every CTC label exactly once")
    labels = [label for label, index in sorted(vocab.items(), key=lambda item: item[1])]
    minimum, maximum = sample_bounds(config, frames)
    weights = load_weights(root, config)
    quant = None if quantization is None else quantization_module.quant_context(config, weights, quantization)
    writer.set_header(family="wav2vec2_conformer", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", compile_engine(config, weights, frames, request.verbose, precision, quant))
    writer.add_json("runtime.json", {"schema_version": 1, "labels": labels, "blank_id": config["pad_token_id"],
        "max_frames": frames, "min_samples": minimum, "max_samples": maximum, "sample_rate": SAMPLE_RATE})
