# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static FP32 Wan2.1 VAE over one causal video chunk."""

from pathlib import Path

import numpy as np

from .denoiser import _Graph
from .denoiser_layout import LatentLayout


def latent_layout(frames: int, height: int, width: int) -> LatentLayout:
    if (
        not 5 <= frames <= 93
        or (frames - 1) % 4
        or height <= 0
        or width <= 0
        or height % 16
        or width % 16
    ):
        raise ValueError(
            "Cosmos Transfer2.5 video shape requires 4k+1 frames (5 to 93) and 16-aligned dimensions"
        )
    return LatentLayout((frames - 1) // 4 + 1, height // 8, width // 8)


class _WanGraph(_Graph):
    def __init__(self, trt, network, weights):
        super().__init__(trt, network)
        self.weights = weights

    def weight_f32(self, key):
        from safetensors import SafetensorError

        try:
            value = self.weights.get_tensor(key)
        except SafetensorError as exc:
            raise ValueError(f"Missing Wan VAE tensor {key}") from exc
        if value.dtype != np.float32:
            raise ValueError(f"Wan VAE tensor {key} must have FP32 storage")
        self.host_weights.append(value)
        return value

    def conv(self, tensor, prefix, *, stride=None, pre=None, post=None):
        weight = self.weight_f32(f"{prefix}.weight")
        bias = self.weight_f32(f"{prefix}.bias")
        out_channels, in_channels, *kernel = weight.shape
        dimensions = len(tensor.shape) - 2
        if (
            len(kernel) != dimensions
            or in_channels != tensor.shape[1]
            or bias.shape != (out_channels,)
        ):
            raise ValueError(f"Wan VAE convolution {prefix} does not match its input")
        layer = self.network.add_convolution_nd(tensor, out_channels, tuple(kernel), weight, bias)
        if layer is None:
            raise RuntimeError(f"TensorRT could not add Wan VAE convolution {prefix}")
        if stride is not None:
            layer.stride_nd = stride
        if pre is None:
            pre = (kernel[0] - 1, kernel[1] // 2, kernel[2] // 2) if dimensions == 3 else (0, 0)
        if post is None:
            post = (0, kernel[1] // 2, kernel[2] // 2) if dimensions == 3 else (0, 0)
        layer.pre_padding = pre
        layer.post_padding = post
        return layer.get_output(0)

    def slice(self, tensor, offset, size):
        return self.network.add_slice(tensor, offset, size, (1,) * len(size)).get_output(0)

    def frame_slice(self, tensor, start, count):
        batch, channels, _, height, width = tuple(tensor.shape)
        return self.slice(tensor, (0, 0, start, 0, 0), (batch, channels, count, height, width))

    def norm_channels(self, tensor, prefix):
        channels = int(tensor.shape[1])
        rank = len(tensor.shape)
        shape = (1, channels) + (1,) * (rank - 2)
        gamma = self.constant(self.weight_f32(f"{prefix}.gamma").reshape(shape))
        magnitude = self.network.add_reduce(
            self.unary("ABS", tensor), self.trt.ReduceOperation.MAX, 1 << 1, True
        ).get_output(0)
        scale = self.binary("MAX", magnitude, self.scalar(1.0, rank))
        value = self.binary("DIV", tensor, scale)
        energy = self.network.add_reduce(
            self.binary("PROD", value, value), self.trt.ReduceOperation.SUM, 1 << 1, True
        ).get_output(0)
        scaled_epsilon = self.binary("DIV", self.scalar(1e-12, rank), scale)
        denominator = self.binary("MAX", self.unary("SQRT", energy), scaled_epsilon)
        value = self.binary("DIV", value, denominator)
        return self.binary(
            "PROD", self.binary("PROD", value, self.scalar(channels**0.5, rank)), gamma
        )

    def silu_f32(self, tensor):
        layer = self.network.add_activation(tensor, self.trt.ActivationType.SIGMOID)
        return self.binary("PROD", tensor, layer.get_output(0))

    def residual(self, tensor, prefix):
        first = self.silu_f32(self.norm_channels(tensor, f"{prefix}.norm1"))
        first = self.conv(first, f"{prefix}.conv1")
        second = self.silu_f32(self.norm_channels(first, f"{prefix}.norm2"))
        second = self.conv(second, f"{prefix}.conv2")
        skip = tensor
        if tensor.shape[1] != second.shape[1]:
            skip = self.conv(tensor, f"{prefix}.conv_shortcut")
        return self.binary("SUM", skip, second)

    def flatten_frames(self, tensor):
        batch, channels, time, height, width = tuple(tensor.shape)
        rows = self.shape(tensor, (batch, channels, time, height, width), (0, 2, 1, 3, 4))
        return self.shape(rows, (batch * time, channels, height, width))

    def restore_frames(self, tensor):
        time, channels, height, width = tuple(tensor.shape)
        return self.shape(tensor, (1, time, channels, height, width), (0, 2, 1, 3, 4))

    def spatial_attention(self, tensor, prefix):
        frames = self.flatten_frames(tensor)
        time, channels, height, width = tuple(frames.shape)
        norm = self.norm_channels(frames, f"{prefix}.norm")
        qkv = self.conv(norm, f"{prefix}.to_qkv")
        qkv = self.shape(qkv, (time, 1, 3 * channels, height * width), (0, 1, 3, 2))
        query, key, value = (self.cut_last(qkv, i * channels, channels) for i in range(3))
        query = self.binary("PROD", query, self.scalar(channels**-0.5, 4))
        attention = self.network.add_attention(
            query, key, value, self.trt.AttentionNormalizationOp.SOFTMAX, False
        )
        if attention is None:
            raise RuntimeError(f"TensorRT could not add Wan VAE attention {prefix}")
        attention.decomposable = True
        result = self.shape(attention.get_output(0), (time, height, width, channels), (0, 3, 1, 2))
        return self.binary("SUM", tensor, self.restore_frames(self.conv(result, f"{prefix}.proj")))

    def temporal_down(self, tensor, prefix):
        first = self.frame_slice(tensor, 0, 1)
        tail = self.conv(tensor, prefix, stride=(2, 1, 1), pre=(0, 0, 0))
        return self.concat([first, tail], axis=2)

    def temporal_up(self, tensor, prefix):
        _, channels, time, height, width = tuple(tensor.shape)
        first = self.frame_slice(tensor, 0, 1)
        tail = self.frame_slice(tensor, 1, time - 1)
        tail = self.conv(tail, prefix, pre=(2, 0, 0))
        tail = self.shape(tail, (1, 2, channels, time - 1, height, width), (0, 2, 3, 1, 4, 5))
        tail = self.shape(tail, (1, channels, 2 * (time - 1), height, width))
        return self.concat([first, tail], axis=2)

    def spatial_down(self, tensor, prefix):
        rows = self.flatten_frames(tensor)
        return self.restore_frames(self.conv(rows, prefix, stride=(2, 2), post=(1, 1)))

    def spatial_up(self, tensor, prefix):
        rows = self.flatten_frames(tensor)
        resize = self.network.add_resize(rows)
        resize.resize_mode = self.trt.InterpolationMode.NEAREST
        resize.scales = (1.0, 1.0, 2.0, 2.0)
        return self.restore_frames(self.conv(resize.get_output(0), prefix, pre=(1, 1), post=(1, 1)))

    def mid(self, rows, side):
        prefix = f"{side}.mid_block"
        rows = self.residual(rows, f"{prefix}.resnets.0")
        rows = self.spatial_attention(rows, f"{prefix}.attentions.0")
        return self.residual(rows, f"{prefix}.resnets.1")

    def encode(self, video):
        rows = self.conv(video, "encoder.conv_in")
        for block in range(11):
            prefix = f"encoder.down_blocks.{block}"
            if block in (2, 5, 8):
                rows = self.spatial_down(rows, f"{prefix}.resample.1")
                if block in (5, 8):
                    rows = self.temporal_down(rows, f"{prefix}.time_conv")
            else:
                rows = self.residual(rows, prefix)
        rows = self.mid(rows, "encoder")
        rows = self.silu_f32(self.norm_channels(rows, "encoder.norm_out"))
        return self.conv(self.conv(rows, "encoder.conv_out"), "quant_conv")

    def decode(self, latents):
        rows = self.conv(self.conv(latents, "post_quant_conv"), "decoder.conv_in")
        rows = self.mid(rows, "decoder")
        for level in range(4):
            prefix = f"decoder.up_blocks.{level}"
            for block in range(3):
                rows = self.residual(rows, f"{prefix}.resnets.{block}")
            if level < 3:
                if level < 2:
                    rows = self.temporal_up(rows, f"{prefix}.upsamplers.0.time_conv")
                rows = self.spatial_up(rows, f"{prefix}.upsamplers.0.resample.1")
        rows = self.silu_f32(self.norm_channels(rows, "decoder.norm_out"))
        video = self.conv(rows, "decoder.conv_out")
        lower = self.binary("MAX", video, self.scalar(-1.0, 5))
        return self.binary("MIN", lower, self.scalar(1.0, 5))


class _StreamingWanGraph(_WanGraph):
    """One Wan causal step with explicit, per-layer frame histories."""

    def __init__(self, trt, network, weights, *, first):
        super().__init__(trt, network, weights)
        self.first = first

    def _zeros(self, shape):
        zeros = self.scalar(0.0, len(shape))
        rank = len(shape)
        layer = self.network.add_slice(zeros, (0,) * rank, shape, (1,) * rank)
        layer.mode = self.trt.SampleMode.WRAP
        return layer.get_output(0)

    def _history(self, tensor, prefix, count, *, first_zero=False):
        batch, channels, time, height, width = tuple(tensor.shape)
        shape = (batch, channels, count, height, width)
        if self.first:
            if first_zero:
                tail = self._zeros(shape)
            elif time < count:
                zero = self._zeros((batch, channels, count - time, height, width))
                tail = self.concat([zero, tensor], axis=2)
            else:
                tail = self.frame_slice(tensor, time - count, count)
            extended = tensor
        else:
            history = self.network.add_input(f"cache_in.{prefix}", self.trt.float32, shape)
            extended = self.concat([history, tensor], axis=2)
            tail = self.frame_slice(extended, time, count)
        endpoint = self.network.add_identity(tail).get_output(0)
        endpoint.name = f"cache_out.{prefix}"
        self.network.mark_output(endpoint)
        return extended

    def conv(self, tensor, prefix, *, stride=None, pre=None, post=None):
        shape = self.weights.get_slice(f"{prefix}.weight").get_shape()
        if len(shape) == 5 and shape[2] > 1 and pre is None:
            tensor = self._history(tensor, prefix, shape[2] - 1)
            if not self.first:
                pre = (0, shape[3] // 2, shape[4] // 2)
        return super().conv(tensor, prefix, stride=stride, pre=pre, post=post)

    def temporal_down(self, tensor, prefix):
        extended = self._history(tensor, prefix, 1)
        if self.first:
            return tensor
        return super().conv(extended, prefix, stride=(2, 1, 1), pre=(0, 0, 0))

    def temporal_up(self, tensor, prefix):
        extended = self._history(tensor, prefix, 2, first_zero=True)
        if self.first:
            return tensor
        _, channels, time, height, width = tuple(tensor.shape)
        output = super().conv(extended, prefix, pre=(0, 0, 0))
        output = self.shape(output, (1, 2, channels, time, height, width), (0, 2, 3, 1, 4, 5))
        return self.shape(output, (1, channels, 2 * time, height, width))


def build_vae(
    weights_path: Path,
    layout: LatentLayout,
    *,
    encode: bool,
    verbose: bool,
    step: str | None = None,
) -> bytes:
    import tensorrt as trt
    from safetensors import safe_open

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    with safe_open(weights_path, framework="np") as weights:
        if step not in (None, "first", "next"):
            raise ValueError(f"Unsupported Wan VAE step {step!r}")
        graph = (
            _WanGraph(trt, network, weights)
            if step is None
            else _StreamingWanGraph(trt, network, weights, first=step == "first")
        )
        if encode:
            frames = 1 + 4 * (layout.frames - 1) if step is None else (1 if step == "first" else 4)
            shape = (1, 3, frames, layout.height * 8, layout.width * 8)
            source = network.add_input("video", trt.float32, shape)
            output = graph.encode(source)
            output.name = "posterior"
        else:
            shape = (
                layout.velocity_shape if step is None else (1, 16, 1, layout.height, layout.width)
            )
            source = network.add_input("latents", trt.float32, shape)
            output = graph.decode(source)
            output.name = "video"
        network.mark_output(output)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            role = "encoder" if encode else "decoder"
            raise RuntimeError(f"TensorRT failed to build the Wan VAE {role}")
        return bytes(plan)
