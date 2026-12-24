# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sapiens2 patch/register tokens, 2D rotary attention and pose heatmap head."""

import json
import re
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .quantization import FORMATS, graph_input_scales, load_activation_scales, quantize_fp8_weight


def normalize_weights(raw):
    result = {}

    def store(key, value):
        if key in result:
            raise ValueError("sapiens2 duplicate normalized weight " + key)
        result[key] = np.ascontiguousarray(value, dtype=np.float32)

    for name, value in raw.items():
        # Transformers regenerates inverse frequencies from rope_theta and
        # explicitly ignores the original checkpoint's rounded periods buffer.
        if name == "backbone.rope_embed.periods":
            continue
        if not name.startswith("backbone.") and not name.startswith("decode_head."):
            store(name, value)
            continue
        if name.startswith("backbone."):
            tail = name[len("backbone.") :]
            if tail == "cls_token":
                key = "model.embeddings.cls_token"
            elif tail == "storage_tokens":
                key = "model.embeddings.register_tokens"
            elif tail.startswith("patch_embed.projection."):
                key = "model.embeddings.patch_embeddings." + tail[len("patch_embed.projection.") :]
            elif tail.startswith("ln1."):
                key = "model.norm." + tail[4:]
            else:
                key = "model." + re.sub(r"^blocks\.(\d+)\.", r"model.layer.\1.", tail)
                for old, new in (
                    ("attn.proj.", "attention.o_proj."),
                    ("attn.wq.", "attention.q_proj."),
                    ("attn.wk.", "attention.k_proj."),
                    ("attn.wv.", "attention.v_proj."),
                    ("attn.q_norm.", "attention.q_norm."),
                    ("attn.k_norm.", "attention.k_norm."),
                    ("attn.gamma.weight", "layer_scale1.lambda1"),
                    ("ffn.w3.", "mlp.down_proj."),
                    (".ln1.", ".norm1."),
                    (".ln2.", ".norm2."),
                ):
                    key = key.replace(old, new)
                if "ffn.w12." in key:
                    gate, up = np.split(value, 2, axis=0)
                    store(key.replace("ffn.w12.", "mlp.gate_proj."), gate)
                    store(key.replace("ffn.w12.", "mlp.up_proj."), up)
                    continue
        else:
            key = name
            key = re.sub(
                r"^decode_head\.deconv_layers\.(0|3)\.weight$",
                lambda m: f"decode_head.upsample_layers.{int(m[1]) // 3}.convolution.weight",
                key,
            )
            key = re.sub(
                r"^decode_head\.conv_layers\.(0|3|6)\.(weight|bias)$",
                lambda m: f"decode_head.conv_layers.{int(m[1]) // 3}.convolution.{m[2]}",
                key,
            )
            key = key.replace("decode_head.conv_pose.", "decode_head.predictor.")
        store(key, value)
    return result


_TYPES = {"fp32": trt.float32, "fp16": trt.float16}
_NUMPY = {trt.float32: np.float32, trt.float16: np.float16}


class Graph:
    def __init__(self, network, config, weights, debug=False, precision="fp32", fp8=None):
        self.n, self.c, self.w, self.debug = network, config, weights, debug
        self.storage = []
        # Static FP8 input scale per projection (graph name); the others stay unquantized.
        self.fp8 = dict(fp8 or {})
        self.quantized = {}
        # Compute type of the patch embedding, projections, attention and head convolutions.
        # The residual stream and the normalization statistics stay FP32: the stream reaches
        # about 5e3 on real images, where fp16 keeps only two to three significant digits.
        self.dtype = _TYPES[precision]
        self.residual = trt.float32

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"sapiens2 missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"sapiens2 nonfinite tensor {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            kind = _NUMPY.get(x.dtype, np.float32)
            y = self.constant(np.full((1,) * len(x.shape), y, np.float32), kind)
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def output(self, x, name):
        x = self.cast(x, trt.float32)
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def emit(self, x, name):
        if self.debug:
            self.output(x, name)
        return x

    def fp8_input(self, x, scale):
        """``x`` through one static FP8 Quantize/Dequantize, shared by the GEMMs reading it."""
        key = (x.name, scale)
        if key not in self.quantized:
            factor = self.constant(np.array([scale], np.float32))
            q = self.n.add_quantize(x, factor, trt.DataType.FP8).get_output(0)
            self.quantized[key] = self.n.add_dequantize(q, factor, x.dtype).get_output(0)
        return self.quantized[key]

    def fp8_weight(self, w, dtype):
        """FP8 e4m3 constant of ``w [out, in]`` with one scale per output channel, dequantized."""
        packed, scale = quantize_fp8_weight(w)
        self.storage += [packed, scale]
        stored = self.n.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        layer = self.n.add_dequantize(stored, self.constant(scale), dtype)
        layer.axis = 0
        return layer.get_output(0)

    def linear(self, x, name):
        w = self.weight(name + ".weight")
        rank = len(x.shape)
        kind = _NUMPY[x.dtype]
        if name in self.fp8:
            rhs = self.reshape(self.fp8_weight(w, x.dtype), (1,) * (rank - 2) + w.shape)
            y = self.n.add_matrix_multiply(
                self.fp8_input(x, self.fp8[name]),
                trt.MatrixOperation.NONE,
                rhs,
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        else:
            rhs = self.constant(w.T.reshape((1,) * (rank - 2) + w.T.shape), kind)
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
            ).get_output(0)
        if name + ".bias" in self.w:
            y = self.add(
                y,
                self.constant(self.weight(name + ".bias").reshape((1,) * (rank - 1) + (-1,)), kind),
            )
        return y

    def rms(self, x, name, eps):
        """RMS normalization in FP32, returned in the compute type."""
        x = self.cast(x, trt.float32)
        rank = len(x.shape)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        root = self.n.add_unary(self.add(mean, eps), trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(x, root, trt.ElementWiseOperation.DIV)
        y = self.mul(
            normalized,
            self.constant(self.weight(name + ".weight").reshape((1,) * (rank - 1) + (-1,))),
        )
        return self.cast(y, self.dtype)

    def conv(self, x, name, transpose=False, stride=1, pad=0):
        kind = _NUMPY[x.dtype]
        w = self.weight(name + ".weight").astype(kind)
        self.storage.append(w)
        bias = trt.Weights()
        if name + ".bias" in self.w:
            b = self.weight(name + ".bias").astype(kind)
            self.storage.append(b)
            bias = trt.Weights(b)
        layer = (self.n.add_deconvolution_nd if transpose else self.n.add_convolution_nd)(
            x, w.shape[1] if transpose else w.shape[0], tuple(w.shape[-2:]), trt.Weights(w), bias
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (pad, pad)
        return layer.get_output(0)

    def instance_norm(self, x):
        """Instance normalization in FP32, returned in the input type."""
        kind = x.dtype
        x = self.cast(x, trt.float32)
        axes = (1 << 2) | (1 << 3)
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = self.sub(x, mean)
        variance = self.n.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        root = self.n.add_unary(self.add(variance, 1e-5), trt.UnaryOperation.SQRT).get_output(0)
        return self.cast(self.binary(centered, root, trt.ElementWiseOperation.DIV), kind)

    def silu(self, x):
        return self.mul(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def rotary(self, x, height, width):
        dim = x.shape[-1]
        prefix = 1 + self.c["num_register_tokens"]
        patches = height * width
        ys = (np.arange(height, dtype=np.float32) + np.float32(0.5)) / np.float32(height)
        xs = (np.arange(width, dtype=np.float32) + np.float32(0.5)) / np.float32(width)
        coords = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2) * np.float32(
            2
        ) - np.float32(1)
        inverse = np.float32(1) / np.power(
            np.float32(self.c["rope_theta"]),
            np.arange(dim // 4, dtype=np.float32) * np.float32(4 / dim),
        )
        angles = (np.float32(2 * np.pi) * coords[..., None] * inverse[None, None]).reshape(
            patches, dim // 2
        )
        angles = np.tile(angles, (1, 2))
        cos = np.concatenate((np.ones((prefix, dim), np.float32), np.cos(angles)), 0)
        sin = np.concatenate((np.zeros((prefix, dim), np.float32), np.sin(angles)), 0)
        first = self.n.add_slice(
            x, (0, 0, 0, 0), (1, x.shape[1], prefix + patches, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = self.n.add_slice(
            x, (0, 0, 0, dim // 2), (1, x.shape[1], prefix + patches, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        concat = self.n.add_concatenation([self.mul(second, -1), first])
        concat.axis = 3
        kind = _NUMPY[x.dtype]
        return self.add(
            self.mul(x, self.constant(cos[None, None], kind)),
            self.mul(concat.get_output(0), self.constant(sin[None, None], kind)),
        )

    def attention(self, x, p, index, height, width):
        c = self.c
        heads = c["num_attention_heads"]
        kv = c["num_key_value_heads_per_layer"][index]
        dim = c["hidden_size"] // heads
        tokens = x.shape[1]
        values = []
        for part, nheads in (("q", heads), ("k", kv), ("v", kv)):
            t = self.reshape(
                self.linear(x, p + "." + part + "_proj"), (1, tokens, nheads, dim), (0, 2, 1, 3)
            )
            if part != "v":
                t = self.rms(t, p + "." + part + "_norm", c["rms_norm_eps"])
                t = self.rotary(t, height, width)
            if nheads != heads:
                repeat = self.constant(
                    np.repeat(np.arange(kv, dtype=np.int32), heads // kv), np.int32
                )
                t = self.n.add_gather(t, repeat, 1).get_output(0)
            values.append(t)
        q, k, v = values
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probs = self.n.add_softmax(self.mul(scores, dim**-0.5))
        probs.axes = 1 << 3
        context = self.n.add_matrix_multiply(
            probs.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merge = self.n.add_shuffle(context)
        merge.first_transpose = (0, 2, 1, 3)
        merge.reshape_dims = (1, tokens, c["hidden_size"])
        return self.linear(merge.get_output(0), p + ".o_proj")

    def build(self):
        c = self.c
        height, width = c["image_size"]
        patch = c["patch_size"]
        hidden = c["hidden_size"]
        h, w = height // patch, width // patch
        x = self.n.add_input("pixel_values", trt.float32, (1, 3, height, width))
        x = self.conv(self.cast(x, self.dtype), "model.embeddings.patch_embeddings", stride=patch)
        x = self.cast(self.reshape(x, (1, hidden, h * w), (0, 2, 1)), self.residual)
        kind = _NUMPY[self.residual]
        concat = self.n.add_concatenation(
            [
                self.constant(self.weight("model.embeddings.cls_token"), kind),
                self.constant(self.weight("model.embeddings.register_tokens"), kind),
                x,
            ]
        )
        concat.axis = 1
        x = self.emit(concat.get_output(0), "embeddings")
        for i in range(c["num_hidden_layers"]):
            p = f"model.model.layer.{i}"
            y = self.attention(
                self.rms(x, p + ".norm1", c["rms_norm_eps"]), p + ".attention", i, h, w
            )
            scale = self.weight(p + ".layer_scale1.lambda1").reshape(1, 1, -1)
            x = self.add(x, self.mul(self.cast(y, self.residual), self.constant(scale, kind)))
            y = self.rms(x, p + ".norm2", c["rms_norm_eps"])
            y = self.mul(
                self.silu(self.linear(y, p + ".mlp.gate_proj")), self.linear(y, p + ".mlp.up_proj")
            )
            y = self.cast(self.linear(y, p + ".mlp.down_proj"), self.residual)
            x = self.emit(self.add(x, y), f"layer_{i}")
        x = self.emit(self.rms(x, "model.norm", c["rms_norm_eps"]), "hidden")
        prefix = 1 + c["num_register_tokens"]
        x = self.n.add_slice(x, (0, prefix, 0), (1, h * w, hidden), (1, 1, 1)).get_output(0)
        x = self.reshape(x, (1, h, w, hidden), (0, 3, 1, 2))
        for i, kernel in enumerate(c["head_config"]["upsample_kernel_sizes"]):
            x = self.conv(
                x, f"decode_head.upsample_layers.{i}.convolution", transpose=True, stride=2, pad=1
            )
            x = self.emit(self.silu(self.instance_norm(x)), f"upsample_{i}")
        for i, kernel in enumerate(c["head_config"]["conv_kernel_sizes"]):
            x = self.conv(x, f"decode_head.conv_layers.{i}.convolution")
            x = self.emit(self.silu(self.instance_norm(x)), f"head_{i}")
        self.output(self.conv(x, "decode_head.predictor"), "heatmaps")


def compile_engine(config, weights, verbose=False, debug=False, precision="fp32", fp8=None):
    """Serialize the pose engine; ``fp8`` maps projection names to static FP8 input scales."""
    if fp8 and precision != "fp16":
        raise ValueError("sapiens2 FP8 quantization requires precision fp16")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if fp8:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, debug, precision, fp8)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("sapiens2 TensorRT pose build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("sapiens2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("sapiens2 does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if request.task != "keypoint_detection" or precision not in _TYPES or request.backend != "trt":
        raise ValueError("sapiens2 requires keypoint_detection, fp16 or FP32 and backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("max_sequence_length", request.max_sequence_length, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"sapiens2 does not support {field}")
    if request.image_height not in (None, 1024) or request.image_width not in (None, 768):
        raise ValueError("sapiens2 requires 1024x768 crops")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"sapiens2 quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and precision != "fp16":
        raise ValueError(f"sapiens2 quantization={quantization} requires precision fp16")
    root = Path(request.model_dir)
    from transformers import Sapiens2Config

    raw = json.loads((root / "config.json").read_text())
    if raw.get("model_type") != "sapiens2" or raw.get("architectures") != [
        "Sapiens2ForPoseEstimation"
    ]:
        raise ValueError("sapiens2 requires the pose estimation checkpoint")
    c = Sapiens2Config.from_dict(raw).to_dict()
    if (
        c["image_size"] != [1024, 768]
        or c["patch_size"] != 16
        or not c["use_gated_mlp"]
        or c["hidden_act"] != "silu"
        or not c["use_qk_norm"]
        or c["head_config"]["use_pixel_shuffle"]
        or c["head_config"]["upsample_kernel_sizes"] != [4, 4]
        or c["head_config"]["conv_kernel_sizes"] != [1, 1, 1]
    ):
        raise ValueError("sapiens2 unsupported patch, attention or head profile")
    if raw.get("quantization_config") or (root / "hf_quant_config.json").exists():
        raise ValueError("sapiens2 needs the original checkpoint, not a quantized export")
    weights = normalize_weights(load_file(str(root / "model.safetensors")))
    fp8 = None
    if quantization is not None:
        fp8 = graph_input_scales(c, load_activation_scales(c))
    head = {f"upsample_layers.{i}.convolution": 4 for i in range(2)}
    head.update({f"conv_layers.{i}.convolution": 1 for i in range(3)})
    head["predictor"] = 1
    for layer, kernel in head.items():
        weight = weights[f"decode_head.{layer}.weight"]
        if weight.ndim != 4 or weight.shape[2:] != (kernel, kernel):
            raise ValueError(f"sapiens2 requires a {kernel}x{kernel} head kernel for {layer}")
    labels = weights["decode_head.predictor.weight"].shape[0]
    if labels != 308:
        raise ValueError("sapiens2 requires the 308-point pose head")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if (
        processor.get("size") != {"height": 1024, "width": 768}
        or processor.get("do_center_crop", False)
        or not processor.get("do_normalize", True)
        or not processor.get("do_rescale", True)
        or processor.get("rescale_factor", 1 / 255) != 1 / 255
    ):
        raise ValueError("sapiens2 requires the published crop normalization")
    for field, minimum in (("image_mean", 0), ("image_std", 1e-6)):
        values = processor.get(field)
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(v) not in (float, int) or not minimum <= v <= 1 for v in values)
        ):
            raise ValueError(f"sapiens2 invalid crop normalization {field}")
    writer.set_header(family="sapiens2", task=request.task, backend=request.backend)
    writer.add_bytes(
        "pose.plan", compile_engine(c, weights, request.verbose, precision=precision, fp8=fp8)
    )

    writer.add_bytes("postprocess.plan", compile_postprocess(verbose=request.verbose))
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            height=1024,
            width=768,
            heatmap_height=256,
            heatmap_width=192,
            keypoints=308,
            image_mean=processor["image_mean"],
            image_std=processor["image_std"],
        ),
    )


def compile_postprocess(keypoints=308, shape=(256, 192), verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    g = Graph(network, {}, {})
    height, width = shape
    heatmaps = network.add_input("heatmaps", trt.float32, (1, keypoints, height, width))
    scores = network.add_reduce(
        heatmaps, trt.ReduceOperation.MAX, (1 << 2) | (1 << 3), True
    ).get_output(0)
    # Preserve PyTorch's first-index argmax semantics for exact ties.
    equal = network.add_elementwise(heatmaps, scores, trt.ElementWiseOperation.EQUAL).get_output(0)
    candidates = network.add_select(
        equal,
        g.constant(
            np.arange(height * width, dtype=np.int32).reshape(1, 1, height, width), np.int32
        ),
        g.constant(np.full((1, 1, 1, 1), np.iinfo(np.int32).max, np.int32), np.int32),
    ).get_output(0)
    index = network.add_reduce(
        candidates, trt.ReduceOperation.MIN, (1 << 2) | (1 << 3), False
    ).get_output(0)
    divisor = g.constant(np.array([[width]], np.int32), np.int32)
    iy = network.add_elementwise(index, divisor, trt.ElementWiseOperation.FLOOR_DIV).get_output(0)
    ix = g.sub(index, g.mul(iy, divisor))
    # Torchvision's 11x11 Gaussian blur, zero padding, and per-map max preservation.
    radius = 5
    coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = np.float32(2.0)
    kernel = np.exp(np.float32(-0.5) * (coordinates / sigma) ** 2)
    kernel = kernel / kernel.sum()
    weights = np.tile((kernel[:, None] * kernel[None, :])[None, None], (keypoints, 1, 1, 1)).astype(
        np.float32
    )
    g.storage.append(weights)
    blur = network.add_convolution_nd(
        heatmaps, keypoints, (11, 11), trt.Weights(weights), trt.Weights()
    )
    blur.num_groups = keypoints
    blur.padding_nd = (5, 5)
    blurred = blur.get_output(0)
    maximum = network.add_reduce(
        blurred, trt.ReduceOperation.MAX, (1 << 2) | (1 << 3), True
    ).get_output(0)
    positive = network.add_elementwise(
        maximum, g.constant(np.zeros((1, 1, 1, 1), np.float32)), trt.ElementWiseOperation.GREATER
    ).get_output(0)
    safe = network.add_select(
        positive, maximum, g.constant(np.ones((1, 1, 1, 1), np.float32))
    ).get_output(0)
    scale = network.add_select(
        positive,
        g.binary(scores, safe, trt.ElementWiseOperation.DIV),
        g.constant(np.ones((1, 1, 1, 1), np.float32)),
    ).get_output(0)
    logmap = g.mul(blurred, scale)
    logmap = network.add_elementwise(
        logmap, g.constant(np.full((1, 1, 1, 1), 1e-3, np.float32)), trt.ElementWiseOperation.MAX
    ).get_output(0)
    logmap = network.add_elementwise(
        logmap, g.constant(np.full((1, 1, 1, 1), 50, np.float32)), trt.ElementWiseOperation.MIN
    ).get_output(0)
    logmap = network.add_unary(logmap, trt.UnaryOperation.LOG).get_output(0)
    for axis, size in ((2, height), (3, width)):
        positions = np.pad(np.arange(size, dtype=np.int32), (1, 1), mode="edge")
        logmap = network.add_gather(logmap, g.constant(positions, np.int32), axis).get_output(0)
    flattened = g.reshape(logmap, (-1,))
    padded_width = width + 2
    flat_index = g.add(
        g.add(ix, g.constant(np.array([[1]], np.int32), np.int32)),
        g.mul(
            g.add(iy, g.constant(np.array([[1]], np.int32), np.int32)),
            g.constant(np.array([[padded_width]], np.int32), np.int32),
        ),
    )
    flat_index = g.add(
        flat_index,
        g.constant(
            (np.arange(keypoints, dtype=np.int32) * (height + 2) * (width + 2))[None], np.int32
        ),
    )

    def at(delta):
        offset = g.constant(np.array([[delta]], np.int32), np.int32)
        return network.add_gather(flattened, g.add(flat_index, offset), 0).get_output(0)

    center, left, right, up, down, diagonal, reverse = [
        at(i) for i in (0, -1, 1, -padded_width, padded_width, padded_width + 1, -padded_width - 1)
    ]
    dx = g.mul(g.sub(right, left), 0.5)
    dy = g.mul(g.sub(down, up), 0.5)
    xx = g.add(g.add(g.sub(right, g.mul(center, 2)), left), np.finfo(np.float32).eps)
    yy = g.add(g.add(g.sub(down, g.mul(center, 2)), up), np.finfo(np.float32).eps)
    cross = g.sub(diagonal, right)
    cross = g.sub(cross, down)
    cross = g.add(cross, center)
    cross = g.add(cross, center)
    cross = g.sub(cross, left)
    cross = g.sub(cross, up)
    xy = g.mul(g.add(cross, reverse), 0.5)
    determinant = g.sub(g.mul(xx, yy), g.mul(xy, xy))
    ox = g.binary(g.sub(g.mul(yy, dx), g.mul(xy, dy)), determinant, trt.ElementWiseOperation.DIV)
    oy = g.binary(
        g.add(g.mul(g.mul(xy, -1), dx), g.mul(xx, dy)), determinant, trt.ElementWiseOperation.DIV
    )
    x = g.sub(network.add_cast(ix, trt.float32).get_output(0), ox)
    y = g.sub(network.add_cast(iy, trt.float32).get_output(0), oy)
    points = network.add_concatenation(
        [g.reshape(x, (1, keypoints, 1)), g.reshape(y, (1, keypoints, 1))]
    )
    points.axis = 2
    g.output(points.get_output(0), "keypoints")
    g.output(g.reshape(scores, (1, keypoints)), "scores")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("sapiens2 keypoint postprocessing engine build failed")
    return bytes(plan)
