# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build deterministic VibeVoice acoustic encoding and decoding engines (fp16 by default, or FP32)."""

import json
from math import prod
from pathlib import Path

import ml_dtypes  # noqa: F401 (registers NumPy bfloat16 for safetensors)
import numpy as np
from safetensors import safe_open


FAMILY = "vibevoice_acoustic_tokenizer"
TASK = "audio_to_audio"
CHANNELS = 1
FILTERS = 32
LATENT_SIZE = 64
KERNEL = 7
EXPANSION = 4
RMS_EPS = 1e-5
RATIOS = (2, 2, 4, 5, 5, 8)
DEPTHS = (3, 3, 3, 3, 3, 3, 8)
HOP_LENGTH = prod(RATIOS)
# fp16 (the default) runs the convolutions in float16; fp32 runs every layer in float32.
PRECISIONS = ("fp16", "fp32")

_MODEL = {
    "model_type": FAMILY,
    "architectures": ["VibeVoiceAcousticTokenizerModel"],
    "dtype": "bfloat16",
    "torch_dtype": "bfloat16",
    "channels": CHANNELS,
    "num_filters": FILTERS,
    "hidden_size": LATENT_SIZE,
    "kernel_size": KERNEL,
    "ffn_expansion": EXPANSION,
    "rms_norm_eps": RMS_EPS,
    "hidden_act": "gelu",
    "downsampling_ratios": list(RATIOS),
    "depths": list(DEPTHS),
    "upsampling_ratios": list(RATIOS[::-1]),
    "decoder_depths": list(DEPTHS[::-1]),
}
_PROCESSOR = {
    "feature_extractor_type": "VibeVoiceAcousticTokenizerFeatureExtractor",
    "feature_size": CHANNELS,
    "sampling_rate": 24000,
    "normalize_audio": True,
    "target_dB_FS": -25.0,
    "eps": 1e-6,
    "padding_side": "right",
    "padding_value": 0.0,
}


def _matches_config_value(stored, expected):
    if isinstance(expected, list):
        return isinstance(stored, list) and len(stored) == len(expected) and all(
            _matches_config_value(item, required)
            for item, required in zip(stored, expected, strict=True)
        )
    if isinstance(expected, float):
        return type(stored) in (int, float) and stored == expected
    return type(stored) is type(expected) and stored == expected


def validate_config(config, processor):
    # Missing fields use the Transformers 5.2.0 defaults for this topology.
    # The checkpoint header independently validates actual tensor storage.
    for source, actual, expected in (
        ("config.json", config, _MODEL),
        ("preprocessor_config.json", processor, _PROCESSOR),
    ):
        if not isinstance(actual, dict):
            raise ValueError(f"{FAMILY} {source} must contain a JSON object")
        for key, value in expected.items():
            stored = actual.get(key, value)
            if not _matches_config_value(stored, value):
                raise ValueError(f"{FAMILY} {source} requires {key}={value!r}, got {stored!r}")


def _stages(tower):
    widths = tuple(FILTERS << index for index in range(len(DEPTHS)))
    if tower == "decoder":
        widths = widths[::-1]
        depths, ratios, input_width = DEPTHS[::-1], RATIOS[::-1], LATENT_SIZE
    else:
        depths, ratios, input_width = DEPTHS, RATIOS, CHANNELS
    names = ("stem", *(f"conv_layers.{index}" for index in range(len(ratios))))
    for name, width, depth, stride in zip(names, widths, depths, (1, *ratios), strict=True):
        yield f"{tower}.{name}", input_width, width, depth, stride
        input_width = width


def _block_tensors(prefix, width):
    expanded = EXPANSION * width
    return {
        f"{prefix}.norm.weight": (width,),
        f"{prefix}.mixer.conv.weight": (width, 1, KERNEL),
        f"{prefix}.mixer.conv.bias": (width,),
        f"{prefix}.gamma": (width,),
        f"{prefix}.ffn_norm.weight": (width,),
        f"{prefix}.ffn.linear1.weight": (expanded, width),
        f"{prefix}.ffn.linear1.bias": (expanded,),
        f"{prefix}.ffn.linear2.weight": (width, expanded),
        f"{prefix}.ffn.linear2.bias": (width,),
        f"{prefix}.ffn_gamma": (width,),
    }


def expected_tensors():
    tensors = {}
    for tower, head in (("encoder", LATENT_SIZE), ("decoder", CHANNELS)):
        for prefix, source, width, depth, stride in _stages(tower):
            kernel = KERNEL if stride == 1 else 2 * stride
            if tower == "decoder" and stride > 1:
                tensors[f"{prefix}.convtr.convtr.weight"] = (source, width, kernel)
                tensors[f"{prefix}.convtr.convtr.bias"] = (width,)
            else:
                tensors[f"{prefix}.conv.conv.weight"] = (width, source, kernel)
                tensors[f"{prefix}.conv.conv.bias"] = (width,)
            for block in range(depth):
                tensors.update(_block_tensors(f"{prefix}.stage.{block}", width))
        tensors[f"{tower}.head.conv.weight"] = (head, width, KERNEL)
        tensors[f"{tower}.head.conv.bias"] = (head,)
    return tensors


class Checkpoint:
    """Validate the declared safetensors layout before allocating the TensorRT graph."""

    def __init__(self, path, expected):
        self.handle = safe_open(path, framework="numpy")
        actual = set(self.handle.keys())
        missing = sorted(expected.keys() - actual)
        unexpected = sorted(actual - expected.keys())
        if missing or unexpected:
            raise ValueError(
                f"{FAMILY} checkpoint tensors: missing {missing[:5]}, unexpected {unexpected[:5]}"
            )
        for name, shape in expected.items():
            tensor = self.handle.get_slice(name)
            if tensor.get_dtype() != "BF16":
                raise ValueError(f"{FAMILY} tensor {name} requires BF16 storage")
            if tuple(tensor.get_shape()) != shape:
                raise ValueError(
                    f"{FAMILY} tensor {name} has shape {tensor.get_shape()}, expected {shape}"
                )

    def float32(self, name):
        weight = np.ascontiguousarray(self.handle.get_tensor(name), dtype=np.float32)
        if not np.isfinite(weight).all():
            raise ValueError(f"{FAMILY} tensor {name} has nonfinite values")
        return weight


class Graph:
    """Encoder or decoder tower.

    ``precision`` sets the type of the convolutions, the activations between them and the
    layer scales (``fp32`` or ``fp16``). The residual stream, the RMS-norm statistics and
    the engine input and output stay float32 in both precisions.
    """

    def __init__(self, trt, network, checkpoint, precision="fp32"):
        self.trt = trt
        self.network = network
        self.checkpoint = checkpoint
        self.weights = []
        self.work = trt.float16 if precision == "fp16" else trt.float32

    def weight(self, name, dtype=np.float32):
        value = self.checkpoint.float32(name).astype(dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"{FAMILY} tensor {name} overflows {np.dtype(dtype).name}")
        self.weights.append(value)
        return value

    def numpy_type(self, x):
        return np.float16 if x.dtype == self.trt.float16 else np.float32

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.network.add_cast(x, dtype).get_output(0)

    def constant(self, value):
        self.weights.append(value)
        return self.network.add_constant(value.shape, value).get_output(0)

    def multiply(self, x, y):
        return self.network.add_elementwise(x, y, self.trt.ElementWiseOperation.PROD).get_output(0)

    def add(self, x, y):
        return self.network.add_elementwise(x, y, self.trt.ElementWiseOperation.SUM).get_output(0)

    def scale(self, x, name):
        weight = self.weight(name, self.numpy_type(x))
        return self.multiply(x, self.constant(weight.reshape(1, -1, 1, 1)))

    def rms_norm(self, x, name):
        """Float32 statistics and scale; the result in the work type."""
        x = self.cast(x, self.trt.float32)
        mean_square = self.network.add_reduce(
            self.multiply(x, x), self.trt.ReduceOperation.AVG, 1 << 1, keep_dims=True
        ).get_output(0)
        offset = self.add(mean_square, self.constant(np.full((1, 1, 1, 1), RMS_EPS, np.float32)))
        root = self.network.add_unary(offset, self.trt.UnaryOperation.SQRT).get_output(0)
        scale = self.network.add_unary(root, self.trt.UnaryOperation.RECIP).get_output(0)
        return self.cast(self.scale(self.multiply(x, scale), name), self.work)

    def conv(self, x, name, *, stride=1, groups=1, transpose=False):
        """Convolution in the work type; ``x`` and the result in the work type."""
        x = self.cast(x, self.work)
        dtype = self.numpy_type(x)
        weight = self.weight(f"{name}.weight", dtype)
        bias = self.weight(f"{name}.bias", dtype)
        # The FFN linears act independently at each time step, as 1x1 convolutions.
        kernel = weight.shape[2] if weight.ndim == 3 else 1
        weights_2d = weight.reshape(weight.shape[0], weight.shape[1], 1, kernel)
        n = self.network
        create = n.add_deconvolution_nd if transpose else n.add_convolution_nd
        layer = create(x, bias.size, (1, kernel), weights_2d, bias)
        layer.name = name
        layer.stride_nd = (1, stride)
        layer.num_groups = groups
        if transpose:
            # The no-cache decoder drops the extra samples at the right edge.
            layer.post_padding = (0, kernel - stride)
        else:
            layer.pre_padding = (0, kernel - stride)
        return layer.get_output(0)

    def residual(self, x, update):
        return self.add(x, self.cast(update, x.dtype))

    def block(self, x, prefix, width):
        mixer = self.rms_norm(x, f"{prefix}.norm.weight")
        mixer = self.conv(mixer, f"{prefix}.mixer.conv", groups=width)
        x = self.residual(x, self.scale(mixer, f"{prefix}.gamma"))
        ffn = self.rms_norm(x, f"{prefix}.ffn_norm.weight")
        ffn = self.conv(ffn, f"{prefix}.ffn.linear1")
        ffn = self.network.add_activation(ffn, self.trt.ActivationType.GELU_ERF).get_output(0)
        ffn = self.conv(ffn, f"{prefix}.ffn.linear2")
        return self.residual(x, self.scale(ffn, f"{prefix}.ffn_gamma"))

    def tower(self, x, tower):
        """``x`` and the result in float32; the residual stream stays float32."""
        for prefix, _, width, depth, stride in _stages(tower):
            if tower == "decoder" and stride > 1:
                x = self.conv(x, f"{prefix}.convtr.convtr", stride=stride, transpose=True)
            else:
                x = self.conv(x, f"{prefix}.conv.conv", stride=stride)
            x = self.cast(x, self.trt.float32)
            for block in range(depth):
                x = self.block(x, f"{prefix}.stage.{block}", width)
        return self.cast(self.conv(x, f"{tower}.head.conv"), self.trt.float32)


def _compile(checkpoint, verbose, tower, precision="fp32"):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)

    if tower == "encoder":
        input_name, output_name, channels, step = "input_values", "latents", CHANNELS, HOP_LENGTH
    else:
        input_name, output_name, channels, step = "latents", "audio", LATENT_SIZE, 1
    inputs = network.add_input(input_name, trt.float32, (1, channels, 1, -1))
    graph = Graph(trt, network, checkpoint, precision)
    output = graph.tower(inputs, tower)
    output.name = output_name
    network.mark_output(output)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        (1, channels, 1, step),
        (1, channels, 1, 10 * step),
        (1, channels, 1, 70 * step),
    )
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"{FAMILY} TensorRT {tower} build failed")
    return plan


def build(request, writer):
    precision = str(request.precision).lower()
    if request.task != TASK or precision not in PRECISIONS:
        raise ValueError(f"{FAMILY} supports fp16 or FP32 {TASK}")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports backend=trt")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError(f"{FAMILY} supports batch one without parallel sharding")
    if request.dynamic_kv_cache:
        raise NotImplementedError("vibevoice_acoustic_tokenizer does not support dynamic_kv_cache")
    if request.graph_transform is not None:
        raise ValueError(f"{FAMILY} does not support graph_transform")
    if request.quantization not in (None, "none") or request.fp32_layers or request.mtp_seq_len:
        raise ValueError(f"{FAMILY} does not support quantization, mixed precision or MTP")
    if any(
        (
            request.max_sequence_length,
            request.image_height,
            request.image_width,
            request.video_num_frames,
        )
    ):
        raise ValueError(f"{FAMILY} does not support text, image or video profiles")

    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    validate_config(config, processor)
    checkpoint = Checkpoint(root / "model.safetensors", expected_tensors())
    writer.set_header(family="vibevoice_acoustic_tokenizer", task=request.task, backend=request.backend)
    for name, tower in (("encode.plan", "encoder"), ("decode.plan", "decoder")):
        writer.add_bytes(name, memoryview(_compile(checkpoint, request.verbose, tower, precision)))
