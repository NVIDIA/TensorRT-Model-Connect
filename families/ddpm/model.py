# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct TensorRT UNet2DModel graph and fixed-large DDPM bundle contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .quantization import SUPPORTED_QUANTIZATIONS, quant_context


def scheduler_alphas(config):
    """Resolve the checkpoint's linear beta schedule at FP32 storage precision."""
    if config.get("beta_schedule") != "linear" or config.get("trained_betas") is not None:
        raise NotImplementedError("ddpm requires a linear beta schedule")
    if config.get("variance_type") != "fixed_large":
        raise NotImplementedError("ddpm currently requires variance_type=fixed_large")
    for field, expected in (("prediction_type", "epsilon"), ("timestep_spacing", "leading"),
                            ("steps_offset", 0), ("thresholding", False), ("clip_sample_range", 1.0),
                            ("rescale_betas_zero_snr", False)):
        if config.get(field, expected) != expected:
            raise NotImplementedError(f"ddpm does not support scheduler {field}")
    if not config.get("clip_sample", True):
        raise NotImplementedError("ddpm requires clipped original-sample prediction")
    steps = config["num_train_timesteps"]
    if type(steps) is not int or steps < 2:
        raise ValueError("ddpm training steps must be an integer greater than one")
    lo, hi = float(config["beta_start"]), float(config["beta_end"])
    if not 0 < lo <= hi < 1:
        raise ValueError("ddpm betas must lie between zero and one")
    betas = np.linspace(lo, hi, steps, dtype=np.float32)
    return np.cumprod((np.float32(1) - betas).astype(np.float64)).astype(np.float32)


def validate_config(config):
    if config.get("_class_name") != "UNet2DModel":
        raise ValueError("ddpm requires UNet2DModel")
    for field, expected in (("in_channels", 3), ("out_channels", 3), ("act_fn", "silu"),
                            ("time_embedding_type", "positional"), ("center_input_sample", False),
                            ("mid_block_scale_factor", 1), ("resnet_time_scale_shift", "default"),
                            ("mid_block_type", "UNetMidBlock2D"), ("add_attention", True),
                            ("class_embed_type", None), ("num_class_embeds", None),
                            ("attention_head_dim", None), ("downsample_padding", 0)):
        if config.get(field, expected) != expected:
            raise NotImplementedError(f"ddpm does not support UNet {field}")
    levels = config["block_out_channels"]
    if not levels or len(levels) != len(config["down_block_types"]) or len(levels) != len(config["up_block_types"]):
        raise ValueError("ddpm down/up block counts must match channel levels")
    groups = config["norm_num_groups"]
    if type(groups) is not int or groups <= 0 or any(type(n) is not int or n <= 0 or n % groups for n in levels):
        raise ValueError("ddpm channel widths must be positive multiples of norm_num_groups")
    attention_groups = config.get("attn_norm_num_groups")
    if attention_groups is not None and attention_groups != groups:
        raise NotImplementedError("ddpm requires matching middle attention and residual group counts")
    if any(name not in {"DownBlock2D", "AttnDownBlock2D"} for name in config["down_block_types"]):
        raise NotImplementedError("ddpm unsupported down block")
    if any(name not in {"UpBlock2D", "AttnUpBlock2D"} for name in config["up_block_types"]):
        raise NotImplementedError("ddpm unsupported up block")
    size = config["sample_size"]
    if type(size) is not int or size <= 0 or size % (2 ** (len(levels) - 1)):
        raise ValueError("ddpm sample_size must survive every downsampling level")
    if type(config["layers_per_block"]) is not int or config["layers_per_block"] <= 0:
        raise ValueError("ddpm layers_per_block must be a positive integer")
    return config


PRECISIONS = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


class Graph:
    """UNet layers in the work type of ``precision``; engine I/O and GroupNorm statistics in FP32."""

    def __init__(self, network, weights, config, precision="fp32", quant=None):
        self.n, self.w, self.c, self.quant = network, weights, config, quant
        self.dtype, self.trt_dtype = PRECISIONS[precision]
        self.constants = []

    def constant(self, values, dtype=None):
        values = np.ascontiguousarray(values, dtype=self.dtype if dtype is None else dtype)
        self.constants.append(values)
        return self.n.add_constant(values.shape, trt.Weights(values)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def silu(self, x):
        sigmoid = self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.binary(x, sigmoid, trt.ElementWiseOperation.PROD)

    def linear(self, x, name):
        weight = self.w[name + ".weight"]
        rank = len(x.shape)
        rhs = self.constant(weight.T.reshape((1,) * (rank - 2) + tuple(weight.T.shape)))
        product = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                                              rhs, trt.MatrixOperation.NONE).get_output(0)
        return self.binary(product, self.constant(self.w[name + ".bias"].reshape((1,) * (rank - 1) + (-1,))))

    def conv(self, x, name, stride=1, padding=0, asymmetric=False):
        if self.quant is not None and self.quant.should_quantize(name):
            layer = self.quant.conv(self.n, x, self.w[name + ".weight"], self.w[name + ".bias"], name)
        else:
            weight = np.ascontiguousarray(self.w[name + ".weight"], dtype=self.dtype)
            bias = np.ascontiguousarray(self.w[name + ".bias"], dtype=self.dtype)
            self.constants += [weight, bias]
            layer = self.n.add_convolution_nd(x, weight.shape[0], tuple(weight.shape[-2:]),
                        trt.Weights(weight), trt.Weights(bias))
        layer.stride_nd = (stride, stride)
        if asymmetric:
            layer.pre_padding = (0, 0)
            layer.post_padding = (1, 1)
        else:
            layer.padding_nd = (padding, padding)
        return layer.get_output(0)

    def norm(self, x, name):
        batch, channels, height, width = x.shape
        groups = self.c["norm_num_groups"]
        # Mean and variance in FP32 for both precisions. In the fp16 engine this measured
        # faster than fp16 statistics, with the same image error.
        grouped = self.reshape(self.cast(x, trt.float32), (batch, groups, channels // groups, height, width))
        norm = self.n.add_normalization(grouped, self.constant(np.ones((1, groups, 1, 1, 1)), np.float32),
                    self.constant(np.zeros((1, groups, 1, 1, 1)), np.float32), (1 << 2) | (1 << 3) | (1 << 4))
        norm.epsilon = self.c["norm_eps"]
        normalized = self.cast(self.reshape(norm.get_output(0), tuple(x.shape)), self.trt_dtype)
        scaled = self.binary(normalized, self.constant(self.w[name + ".weight"].reshape(1, -1, 1, 1)),
                              trt.ElementWiseOperation.PROD)
        return self.binary(scaled, self.constant(self.w[name + ".bias"].reshape(1, -1, 1, 1)))

    def resnet(self, x, time, name):
        hidden = self.conv(self.silu(self.norm(x, name + ".norm1")), name + ".conv1", padding=1)
        time = self.linear(self.silu(time), name + ".time_emb_proj")
        hidden = self.binary(hidden, self.reshape(time, (1, time.shape[-1], 1, 1)))
        hidden = self.conv(self.silu(self.norm(hidden, name + ".norm2")), name + ".conv2", padding=1)
        if name + ".conv_shortcut.weight" in self.w:
            x = self.conv(x, name + ".conv_shortcut")
        return self.binary(x, hidden)

    def attention(self, x, name):
        _, channels, height, width = x.shape
        normed = self.norm(x, name + ".group_norm")
        shuffle = self.n.add_shuffle(normed)
        shuffle.first_transpose = (0, 2, 3, 1)
        shuffle.reshape_dims = (1, height * width, channels)
        tokens = shuffle.get_output(0)
        # This checkpoint serializes the original query/key/value/proj_attn
        # names, before Diffusers renamed them to to_q/to_k/to_v/to_out.0.
        query = self.linear(tokens, name + ".query")
        key = self.linear(tokens, name + ".key")
        value = self.linear(tokens, name + ".value")
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                                              key, trt.MatrixOperation.TRANSPOSE).get_output(0)
        scores = self.binary(scores, self.constant([[[channels ** -0.5]]]), trt.ElementWiseOperation.PROD)
        softmax = self.n.add_softmax(scores)
        softmax.axes = 1 << 2
        context = self.n.add_matrix_multiply(softmax.get_output(0), trt.MatrixOperation.NONE,
                                               value, trt.MatrixOperation.NONE).get_output(0)
        out = self.linear(context, name + ".proj_attn")
        return self.binary(x, self.reshape(out, (1, height, width, channels), (0, 3, 1, 2)))

    def time_embedding(self, timestep, training_steps):
        channels = self.c["block_out_channels"][0]
        half = channels // 2
        frequencies = np.exp(-np.log(10000) * np.arange(half, dtype=np.float32) /
                             (half - self.c.get("freq_shift", 0))).astype(np.float32)
        angles = np.arange(training_steps, dtype=np.float32)[:, None] * frequencies[None, :]
        parts = [np.sin(angles), np.cos(angles)]
        if self.c.get("flip_sin_to_cos", True):
            parts.reverse()
        table = np.concatenate(parts, axis=-1)
        if channels % 2:
            table = np.pad(table, ((0, 0), (0, 1)))
        time = self.n.add_gather(self.constant(table), timestep, 0).get_output(0)
        return self.linear(self.silu(self.linear(time, "time_embedding.linear_1")), "time_embedding.linear_2")

    def build(self, training_steps):
        size = self.c["sample_size"]
        sample = self.cast(self.n.add_input("sample", trt.float32, (1, 3, size, size)), self.trt_dtype)
        timestep = self.n.add_input("timestep", trt.int32, (1,))
        time = self.time_embedding(timestep, training_steps)
        hidden = self.conv(sample, "conv_in", padding=1)
        skips = [hidden]
        for level, block in enumerate(self.c["down_block_types"]):
            for layer in range(self.c["layers_per_block"]):
                hidden = self.resnet(hidden, time, f"down_blocks.{level}.resnets.{layer}")
                if block == "AttnDownBlock2D":
                    hidden = self.attention(hidden, f"down_blocks.{level}.attentions.{layer}")
                skips.append(hidden)
            if level + 1 < len(self.c["down_block_types"]):
                hidden = self.conv(hidden, f"down_blocks.{level}.downsamplers.0.conv", stride=2, asymmetric=True)
                skips.append(hidden)
        hidden = self.resnet(hidden, time, "mid_block.resnets.0")
        hidden = self.attention(hidden, "mid_block.attentions.0")
        hidden = self.resnet(hidden, time, "mid_block.resnets.1")
        for level, block in enumerate(self.c["up_block_types"]):
            for layer in range(self.c["layers_per_block"] + 1):
                concat = self.n.add_concatenation([hidden, skips.pop()])
                concat.axis = 1
                hidden = self.resnet(concat.get_output(0), time, f"up_blocks.{level}.resnets.{layer}")
                if block == "AttnUpBlock2D":
                    hidden = self.attention(hidden, f"up_blocks.{level}.attentions.{layer}")
            if level + 1 < len(self.c["up_block_types"]):
                resize = self.n.add_resize(hidden)
                resize.resize_mode = trt.InterpolationMode.NEAREST
                resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
                resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
                resize.shape = (1, hidden.shape[1], hidden.shape[2] * 2, hidden.shape[3] * 2)
                hidden = self.conv(resize.get_output(0), f"up_blocks.{level}.upsamplers.0.conv", padding=1)
        if skips:
            raise ValueError("ddpm UNet skip stack is unbalanced")
        out = self.cast(self.conv(self.silu(self.norm(hidden, "conv_norm_out")), "conv_out", padding=1),
                        trt.float32)
        out.name = "noise"
        self.n.mark_output(out)


def compile_engine(config, weights, training_steps, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names in the plan so the FP8 kernels can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, weights, config, precision, quant)
    graph.build(training_steps)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("ddpm UNet TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("ddpm does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ddpm does not support max_prefill_tokens")
    if (request.task != "image_generation" or request.precision not in PRECISIONS
            or request.backend != "trt"):
        raise ValueError("ddpm requires image_generation, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("max_sequence_length", request.max_sequence_length, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"ddpm does not support {field}")
    quantization_mode = request.quantization or "none"
    if quantization_mode not in ("none", *SUPPORTED_QUANTIZATIONS):
        raise NotImplementedError(f"ddpm supports quantization none or fp8, not {quantization_mode}")
    if quantization_mode == "fp8" and request.precision != "fp16":
        raise NotImplementedError("ddpm FP8 quantization builds with precision fp16")
    root = Path(request.model_dir)
    config = validate_config(json.loads((root / "config.json").read_text()))
    if request.image_height not in (None, config["sample_size"]) or request.image_width not in (None, config["sample_size"]):
        raise ValueError("ddpm image dimensions are fixed by the checkpoint")
    scheduler = json.loads((root / "scheduler_config.json").read_text())
    alphas = scheduler_alphas(scheduler)
    weights = load_file(str(root / "diffusion_pytorch_model.safetensors"))
    writer.set_header(family="ddpm", task=request.task, backend=request.backend)
    quant = quant_context(weights, config) if quantization_mode == "fp8" else None
    writer.add_bytes("unet.plan", compile_engine(config, weights, len(alphas), request.verbose,
                                                 request.precision, quant))
    writer.add_json("runtime.json", {"schema_version": 1, "image_size": config["sample_size"],
        "num_train_timesteps": len(alphas), "alphas_cumprod": alphas.tolist()})
