# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 causal Wan2.1 VAE for the AnyFlow checkpoint."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import open_weights, validate_vae_tensors
from .denoiser_builder import _Graph


def _spatial_attention_fp32(network, q, k, v):
    # The VAE has head width 384. Keep its score and probability operations
    # explicitly FP32 because this shape need not have a fused TensorRT tactic.
    logits = network.add_matrix_multiply(
        q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    softmax = network.add_softmax(logits)
    softmax.axes = 1 << 3
    supported = network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)
    return supported


class _VaeGraph(_Graph):
    def __init__(self, network, readers, *, decode_first=None, emit_caches=True):
        super().__init__(network, readers)
        self.decode_first = decode_first
        self.cache_count = 0
        self.emit_caches = emit_caches

    def cached_conv(self, values, name, channels, kernel, *, skip=False):
        if not self.emit_caches:
            if skip:
                return values
            spatial = tuple((size - 1) // 2 for size in kernel[1:])
            return self.conv(values, name, channels, kernel, pre=(2, *spatial), post=(0, *spatial))
        _, in_channels, frames, height, width = values.shape
        shape = (1, in_channels, 2, height, width)
        slot = self.cache_count
        self.cache_count += 1
        if self.decode_first:
            history = self.const(np.zeros(shape, dtype=np.float32))
        else:
            history = self.network.add_input(f"cache_{slot}", trt.float32, shape)
        if skip:
            result, new_history = values, history
        else:
            joined = self.concat_time(history, values)
            spatial = tuple((size - 1) // 2 for size in kernel[1:])
            result = self.conv(
                joined, name, channels, kernel, pre=(0, *spatial), post=(0, *spatial)
            )
            new_history = self.slice_time(joined, frames, 2)
        new_history.name = f"next_cache_{slot}"
        self.network.mark_output(new_history)
        return result

    def conv(
        self, values, name, out_channels, kernel, *, stride=(1, 1, 1), pre=(0, 0, 0), post=(0, 0, 0)
    ):
        in_channels = int(values.shape[1])
        weights = self.weights(f"{name}.weight", (out_channels, in_channels, *kernel))
        bias = self.weights(f"{name}.bias", (out_channels,))
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        self.constants.extend((weights, bias))
        layer = self.network.add_convolution_nd(values, out_channels, kernel, weights, bias)
        layer.stride_nd = stride
        layer.pre_padding = pre
        layer.post_padding = post
        return layer.get_output(0)

    def causal(self, values, name, channels):
        if self.decode_first is not None:
            return self.cached_conv(values, name, channels, (3, 3, 3))
        return self.conv(values, name, channels, (3, 3, 3), pre=(2, 1, 1), post=(0, 1, 1))

    def spatial_conv(self, values, name, channels, *, downsample):
        _, in_channels, frames, height, width = values.shape
        output = self.shuffle(
            values, (frames, in_channels, height, width), order=(0, 2, 1, 3, 4), before=True
        )
        weight = np.ascontiguousarray(
            self.weights(f"{name}.weight", (channels, in_channels, 3, 3)), dtype=np.float32
        )
        bias = np.ascontiguousarray(self.weights(f"{name}.bias", (channels,)), dtype=np.float32)
        self.constants.extend((weight, bias))
        conv = self.network.add_convolution_nd(output, channels, (3, 3), weight, bias)
        conv.post_padding = (1, 1)
        if downsample:
            conv.stride_nd = (2, 2)
        else:
            conv.pre_padding = (1, 1)
        output = conv.get_output(0)
        _, channels, height, width = output.shape
        return self.shuffle(output, (1, frames, channels, height, width), order=(0, 2, 1, 3, 4))

    def normalized(self, values, name):
        channels = int(values.shape[1])
        shape = (channels,) + (1,) * (len(values.shape) - 2)
        return self._normalize(values, self.weights(f"{name}.gamma", shape))

    def _normalize(self, values, gamma):
        squares = self.mul(values, values)
        norm = self.network.add_reduce(squares, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
        norm = self.network.add_unary(norm, trt.UnaryOperation.SQRT).get_output(0)
        epsilon = self.const(np.full((1,) * len(values.shape), 1e-12))
        denominator = self.network.add_elementwise(
            norm, epsilon, trt.ElementWiseOperation.MAX
        ).get_output(0)
        inverse = self.network.add_unary(denominator, trt.UnaryOperation.RECIP).get_output(0)
        scale = self.const(gamma.reshape(1, *gamma.shape) * math.sqrt(values.shape[1]))
        return self.mul(self.mul(values, inverse), scale)

    def residual_block(self, values, name, channels):
        shortcut = values
        if values.shape[1] != channels:
            shortcut = self.conv(values, f"{name}.conv_shortcut", channels, (1, 1, 1))
        output = self.causal(
            self.silu(self.normalized(values, f"{name}.norm1")), f"{name}.conv1", channels
        )
        output = self.causal(
            self.silu(self.normalized(output, f"{name}.norm2")), f"{name}.conv2", channels
        )
        return self.add(shortcut, output)

    def slice_time(self, values, start, frames):
        _, c, _, h, w = values.shape
        layer = self.network.add_slice(values, (0, 0, start, 0, 0), (1, c, frames, h, w), (1,) * 5)
        return layer.get_output(0)

    def concat_time(self, first, tail):
        layer = self.network.add_concatenation([first, tail])
        layer.axis = 2
        return layer.get_output(0)

    def downsample(self, values, name, *, temporal):
        channels = int(values.shape[1])
        values = self.spatial_conv(values, f"{name}.resample.1", channels, downsample=True)
        if temporal and values.shape[2] > 1:
            first = self.slice_time(values, 0, 1)
            tail = self.conv(values, f"{name}.time_conv", channels, (3, 1, 1), stride=(2, 1, 1))
            return self.concat_time(first, tail)
        return values

    def upsample(self, values, name, *, temporal):
        _, channels, frames, height, width = values.shape
        if temporal:
            if self.decode_first is None:
                raise ValueError("AnyFlow temporal upsampling requires a decoder profile")
            values = self.cached_conv(
                values, f"{name}.time_conv", 2 * channels, (3, 1, 1), skip=self.decode_first
            )
            if not self.decode_first:
                values = self.shuffle(
                    values, (1, 2, channels, frames, height, width), order=(0, 2, 3, 1, 4, 5)
                )
                values = self.shuffle(values, (1, channels, 2 * frames, height, width))
        layer = self.network.add_resize(values)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.scales = (1.0, 1.0, 1.0, 2.0, 2.0)
        return self.spatial_conv(
            layer.get_output(0), f"{name}.resample.1", channels // 2, downsample=False
        )

    def spatial_attention(self, values, prefix):
        _, channels, frames, height, width = values.shape
        tokens = height * width
        gamma = self.weights(f"{prefix}.norm.gamma", (channels, 1, 1)).reshape(channels, 1, 1, 1)
        normalized = self._normalize(values, gamma)
        flattened = self.shuffle(
            normalized, (frames * tokens, channels), order=(0, 2, 3, 4, 1), before=True
        )
        qkv = self.linear(
            flattened,
            f"{prefix}.to_qkv",
            channels,
            3 * channels,
            fp32=True,
            weight_shape=(3 * channels, channels, 1, 1),
        )
        projections = []
        for part in range(3):
            rows = self.network.add_slice(
                qkv, (0, part * channels), (frames * tokens, channels), (1, 1)
            )
            projections.append(self.shuffle(rows.get_output(0), (frames, 1, tokens, channels)))
        q, k, v = projections
        q = self.mul(q, self.const(np.full((1, 1, 1, 1), 1.0 / math.sqrt(channels))))
        attended = _spatial_attention_fp32(self.network, q, k, v)
        context = self.shuffle(attended, (frames * tokens, channels))
        context = self.linear(
            context,
            f"{prefix}.proj",
            channels,
            channels,
            fp32=True,
            weight_shape=(channels, channels, 1, 1),
        )
        context = self.shuffle(context, (1, frames, height, width, channels), order=(0, 4, 1, 2, 3))
        return self.add(values, context)

    def middle(self, values, component):
        prefix = f"{component}.mid_block"
        values = self.residual_block(values, f"{prefix}.resnets.0", 384)
        values = self.spatial_attention(values, f"{prefix}.attentions.0")
        return self.residual_block(values, f"{prefix}.resnets.1", 384)

    def encode(self, profile, prefix_frames):
        inputs = self.network.add_input(
            "source_video", trt.float32, (1, 3, prefix_frames, profile.height, profile.width)
        )
        output = self.causal(inputs, "encoder.conv_in", 96)
        index = 0
        for level, channels in enumerate((96, 192, 384, 384)):
            for _ in range(2):
                output = self.residual_block(output, f"encoder.down_blocks.{index}", channels)
                index += 1
            if level != 3:
                output = self.downsample(
                    output, f"encoder.down_blocks.{index}", temporal=level != 0
                )
                index += 1
        output = self.middle(output, "encoder")
        output = self.causal(
            self.silu(self.normalized(output, "encoder.norm_out")), "encoder.conv_out", 32
        )
        moments = self.conv(output, "quant_conv", 32, (1, 1, 1))
        _, _, frames, height, width = moments.shape
        mu = self.network.add_slice(moments, (0,) * 5, (1, 16, frames, height, width), (1,) * 5)
        return self.shuffle(
            mu.get_output(0), (1, frames, 16, height, width), order=(0, 2, 1, 3, 4), before=True
        )

    def decode(self, profile):
        _, channels, height, width = profile.latent_shape
        inputs = self.network.add_input("latents", trt.float32, (1, channels, height, width))
        output = self.shuffle(inputs, (1, channels, 1, height, width))
        output = self.conv(output, "post_quant_conv", channels, (1, 1, 1))
        output = self.causal(output, "decoder.conv_in", 384)
        output = self.middle(output, "decoder")
        for level, channels in enumerate((384, 384, 192, 96)):
            prefix = f"decoder.up_blocks.{level}"
            for i in range(3):
                output = self.residual_block(output, f"{prefix}.resnets.{i}", channels)
            if level != 3:
                output = self.upsample(output, f"{prefix}.upsamplers.0", temporal=level != 2)
        output = self.silu(self.normalized(output, "decoder.norm_out"))
        output = self.causal(output, "decoder.conv_out", 3)
        decoded_frames = 1 if self.decode_first else 4
        return self.shuffle(
            output,
            (decoded_frames, 3, profile.height, profile.width),
            order=(0, 2, 1, 3, 4),
            before=True,
        )


def build_vae(
    checkpoint, profile, *, prefix_frames=None, decode_first=None, verbose=False
) -> bytes:
    if (prefix_frames is None) == (decode_first is None):
        raise ValueError("AnyFlow VAE build requires an encoder or decoder profile")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    with open_weights(checkpoint, "diffusion_pytorch_model") as readers:
        validate_vae_tensors(readers)
        graph = _VaeGraph(
            network, readers, decode_first=decode_first, emit_caches=profile.frames > 1
        )
        if prefix_frames is None:
            output = graph.decode(profile)
            output.name = "decoded_video"
        else:
            output = graph.encode(profile, prefix_frames)
            output.name = "encoder_mean"
        network.mark_output(output)
        plan = builder.build_serialized_network(network, config)
        del graph
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the AnyFlow VAE")
    return bytes(plan)
