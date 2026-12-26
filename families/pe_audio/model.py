# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Perception Encoder DAC frontend and frame-level audio transformer in TensorRT.

FP32 builds run every layer in FP32. FP16 builds keep the DAC frontend and the
convolutional patch embedder in FP32 and run the 28 transformer layers and the
feature head in FP16; the norms take their statistics in FP32. The engine input
and output stay FP32. TF32 stays off in both: the DAC convolutions with TF32 (or
FP16) inputs change the features of a pure tone by about 20%. With
``quantization="fp8"`` (FP16 only) the transformer projections run as FP8 GEMMs,
see ``quantization.py``.
"""

import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
import tensorrt as trt

from .quantization import quantize

PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16}
_NUMPY = {trt.float32: np.float32, trt.float16: np.float16}


class Graph:
    def __init__(
        self, network, config, weights, samples=96000, debug=False, dtype=trt.float32, quant=None
    ):
        self.n, self.c, self.w, self.samples, self.debug = network, config, weights, samples, debug
        self.quant = quant
        self.a = config["audio_config"]
        self.storage = []
        # Transformer work type; new floating constants use ``self.work``, which stays
        # FP32 until the frontend is done.
        self.dtype = dtype
        self.work = trt.float32

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"pe_audio missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"pe_audio nonfinite checkpoint tensor {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32, like=None):
        value = np.ascontiguousarray(value, dtype=dtype)
        if value.dtype == np.float32:
            value = np.ascontiguousarray(value.astype(_NUMPY[self.work if like is None else like]))
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y, np.float32), like=x.dtype)
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def output(self, x, name):
        x = self.n.add_identity(self.cast(x, trt.float32)).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def emit(self, x, name):
        if self.debug:
            self.output(x, name)
        return x

    def conv(self, x, name, stride=1, dilation=1, pad=0):
        w = self.weight(name + ".weight")
        b = self.weight(name + ".bias")
        layer = self.n.add_convolution_nd(
            x, w.shape[0], (w.shape[-1], 1), trt.Weights(w[..., None]), trt.Weights(b)
        )
        layer.stride_nd = (stride, 1)
        layer.dilation_nd = (dilation, 1)
        layer.padding_nd = (pad, 0)
        return layer.get_output(0)

    def snake(self, x, name):
        alpha = self.constant(self.weight(name + ".alpha")[..., None])
        sine = self.n.add_unary(self.mul(x, alpha), trt.UnaryOperation.SIN).get_output(0)
        reciprocal = self.n.add_unary(self.add(alpha, 1e-9), trt.UnaryOperation.RECIP).get_output(0)
        return self.add(x, self.mul(reciprocal, self.mul(sine, sine)))

    def silu(self, x):
        return self.mul(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def linear(self, x, name):
        rank = len(x.shape)
        y = self.quant.matmul(self.n, x, name) if self.quant is not None else None
        if y is None:
            w = self.weight(name + ".weight")
            rhs = self.constant(w.T.reshape((1,) * (rank - 2) + w.T.shape), like=x.dtype)
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
            ).get_output(0)
        if name + ".bias" in self.w:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (rank - 1) + (-1,)), like=y.dtype
                ),
            )
        return y

    def rms(self, x, name):
        # FP32 statistics: the FP16 residual stream reaches about 1600, its square overflows.
        dtype = x.dtype
        x = self.cast(x, trt.float32)
        square = self.mul(x, x)
        rank = len(x.shape)
        mean = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(
            0
        )
        inv = self.n.add_unary(
            self.add(mean, self.a["rms_norm_eps"]), trt.UnaryOperation.SQRT
        ).get_output(0)
        x = self.cast(self.binary(x, inv, trt.ElementWiseOperation.DIV), dtype)
        return self.mul(
            x,
            self.constant(
                self.weight(name + ".weight").reshape((1,) * (rank - 1) + (-1,)), like=dtype
            ),
        )

    def groupnorm(self, x, name):
        axes = (1 << 1) | (1 << 2) | (1 << 3)
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = self.sub(x, mean)
        var = self.n.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        deviation = self.n.add_unary(self.add(var, 1e-5), trt.UnaryOperation.SQRT).get_output(0)
        norm = self.binary(centered, deviation, trt.ElementWiseOperation.DIV)
        return self.add(
            self.mul(norm, self.constant(self.weight(name + ".weight").reshape(1, -1, 1, 1))),
            self.constant(self.weight(name + ".bias").reshape(1, -1, 1, 1)),
        )

    def frontend(self, x):
        p = "audio_encoder.embedder.dac_encoder"
        x = self.conv(x, p + ".conv1", pad=3)
        for i, stride in enumerate(self.a["dac_config"]["downsampling_ratios"]):
            b = p + f".block.{i}"
            for j, dilation in enumerate((1, 3, 9), 1):
                u = b + f".res_unit{j}"
                y = self.conv(
                    self.snake(x, u + ".snake1"), u + ".conv1", dilation=dilation, pad=3 * dilation
                )
                y = self.conv(self.snake(y, u + ".snake2"), u + ".conv2")
                x = self.add(x, y)
            x = self.conv(
                self.snake(x, b + ".snake1"), b + ".conv1", stride=stride, pad=(stride + 1) // 2
            )
            self.emit(x, f"dac_{i}")
        x = self.conv(self.snake(x, p + ".snake1"), p + ".conv2", pad=1)
        x = self.conv(x, "audio_encoder.embedder.bottleneck")
        channels, frames = x.shape[1:3]
        x = self.reshape(x, (1, channels, frames), (0, 2, 1))
        x = self.linear(x, "audio_encoder.embedder.data_proj")
        self.emit(x, "embedded")
        cls = self.constant(self.weight("audio_encoder.patch_embedder.class_embedding"))
        concat = self.n.add_concatenation([cls, x])
        concat.axis = 1
        x = concat.get_output(0)
        x = self.reshape(x, (1, frames + 1, self.a["hidden_size"], 1), (0, 2, 1, 3))
        residual = x
        for i in (1, 2):
            b = f"audio_encoder.patch_embedder.resnet_block.block{i}"
            x = self.conv(self.silu(self.groupnorm(x, b + ".groupnorm")), b + ".project", pad=1)
        x = self.add(x, residual)
        x = self.emit(self.reshape(x, (1, self.a["hidden_size"], frames + 1), (0, 2, 1)), "patches")
        self.work = self.dtype
        return self.cast(x, self.dtype)

    def rotary(self, x):
        batch, heads, frames, dim = x.shape
        base = self.a["rope_parameters"]["rope_theta"]
        inverse = 1 / np.power(
            np.float32(base), np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
        )
        angles = np.arange(frames, dtype=np.float32)[:, None] * inverse[None]
        cos = self.constant(np.cos(angles)[None, None, ..., None])
        sin = self.constant(np.sin(angles)[None, None, ..., None])
        pairs = self.reshape(x, (batch, heads, frames, dim // 2, 2))
        evens = self.n.add_slice(
            pairs, (0, 0, 0, 0, 0), (batch, heads, frames, dim // 2, 1), (1, 1, 1, 1, 1)
        ).get_output(0)
        odds = self.n.add_slice(
            pairs, (0, 0, 0, 0, 1), (batch, heads, frames, dim // 2, 1), (1, 1, 1, 1, 1)
        ).get_output(0)
        first = self.sub(self.mul(evens, cos), self.mul(odds, sin))
        second = self.add(self.mul(evens, sin), self.mul(odds, cos))
        concat = self.n.add_concatenation([first, second])
        concat.axis = 4
        return self.reshape(concat.get_output(0), (batch, heads, frames, dim))

    def attention(self, x, name):
        heads, kv, dim = (
            self.a["num_attention_heads"],
            self.a["num_key_value_heads"],
            self.a["head_dim"],
        )
        frames = x.shape[1]
        values = []
        for part, h in (("q", heads), ("k", kv), ("v", kv)):
            t = self.reshape(self.linear(x, name + "." + part + "_proj"), (1, frames, h, dim))
            if part != "v":
                t = self.rms(t, name + "." + part + "_norm")
            t = self.reshape(t, (1, frames, h, dim), (0, 2, 1, 3))
            if part != "v":
                t = self.rotary(t)
            if h != heads:
                indices = self.constant(
                    np.repeat(np.arange(kv, dtype=np.int32), heads // kv), np.int32
                )
                t = self.n.add_gather(t, indices, 1).get_output(0)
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
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (1, frames, heads * dim)
        return self.linear(merged.get_output(0), name + ".o_proj")

    def build(self):
        x = self.n.add_input("input_values", trt.float32, (1, 1, self.samples, 1))
        x = self.frontend(x)
        for i in range(self.a["num_hidden_layers"]):
            p = f"audio_encoder.layers.{i}"
            x = self.add(x, self.attention(self.rms(x, p + ".input_layernorm"), p + ".self_attn"))
            y = self.rms(x, p + ".post_attention_layernorm")
            y = self.mul(
                self.silu(self.linear(y, p + ".mlp.gate_proj")), self.linear(y, p + ".mlp.up_proj")
            )
            x = self.emit(self.add(x, self.linear(y, p + ".mlp.down_proj")), f"layer_{i}")
        x = self.linear(self.rms(x, "audio_encoder.norm"), "audio_encoder.output")
        x = self.n.add_slice(x, (0, 1, 0), (1, x.shape[1] - 1, x.shape[2]), (1, 1, 1)).get_output(0)
        self.emit(x, "encoder_features")
        layer = self.n.add_normalization(
            self.cast(x, trt.float32),
            self.constant(
                self.weight("audio_head.layer_norm.weight").reshape(1, 1, -1), like=trt.float32
            ),
            self.constant(
                self.weight("audio_head.layer_norm.bias").reshape(1, 1, -1), like=trt.float32
            ),
            1 << 2,
        )
        layer.epsilon = 1e-6
        x = self.cast(layer.get_output(0), self.dtype)
        self.output(self.linear(x, "audio_head.proj"), "features")


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def compile_engine(
    config, weights, verbose=False, samples=96000, debug=False, precision="fp32", quant=None
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            # The fused gate/up dual-GEMM kernel does not take FP8 Q/DQ inputs.
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    graph = Graph(network, config, weights, samples, debug, PRECISIONS[precision], quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("pe_audio TensorRT frame-feature build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("pe_audio does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pe_audio does not support max_prefill_tokens")
    if (
        request.task != "audio_features"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError("pe_audio requires audio_features, FP16 or FP32 and backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("max_sequence_length", request.max_sequence_length, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"pe_audio does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("pe_audio supports quantization fp8 or none")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("pe_audio FP8 quantization needs precision fp16")
    root = Path(request.model_dir)
    from transformers import PeAudioConfig

    raw = json.loads((root / "config.json").read_text())
    if raw.get("model_type") != "pe_audio" or raw.get("architectures") != [
        "PeAudioFrameLevelModel"
    ]:
        raise ValueError("pe_audio requires the frame-level perception encoder checkpoint")
    config = PeAudioConfig.from_dict(raw).to_dict()
    a = config["audio_config"]
    d = a["dac_config"]
    if (
        d["sampling_rate"] != 48000
        or d["downsampling_ratios"] != [2, 8, 10, 12]
        or a["hidden_act"] != "silu"
        or a["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("pe_audio unsupported audio geometry or positional encoding")
    if (
        a["hidden_size"],
        a["num_hidden_layers"],
        a["num_attention_heads"],
        a["num_key_value_heads"],
        a["head_dim"],
        d["encoder_hidden_size"],
        d["hidden_size"],
        d["codebook_dim"],
        config["text_config"]["hidden_size"],
    ) != (1792, 28, 14, 14, 128, 64, 1024, 128, 1024):
        raise ValueError("pe_audio requires the published large frame-feature profile")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if (
        processor.get("sampling_rate") != 48000
        or processor.get("hop_length") != 1920
        or processor.get("feature_size") != 1
    ):
        raise ValueError("pe_audio requires the published mono 48 kHz feature extractor")
    with safe_open(root / "model.safetensors", framework="np") as file:
        weights = {
            name: file.get_tensor(name)
            for name in file.keys()
            if name.startswith(("audio_encoder.", "audio_head."))
        }
    quant = quantize(weights, a) if request.quantization == "fp8" else None
    writer.set_header(family="pe_audio", task=request.task, backend=request.backend)
    writer.add_bytes(
        "features.plan",
        compile_engine(config, weights, request.verbose, precision=request.precision, quant=quant),
    )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            sample_rate=48000,
            channels=1,
            samples=96000,
            frames=50,
            hop_length=1920,
            dim=config["text_config"]["hidden_size"],
        ),
    )
