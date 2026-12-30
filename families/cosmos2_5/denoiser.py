# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed, single-chunk Edge ControlNet and velocity network."""

from pathlib import Path

import numpy as np

from .denoiser_inputs import rotary_tables, timestep_frequencies
from .denoiser_layout import (
    CONTROL_RESIDUAL_BLOCKS,
    PATCH_INPUT_PERMUTATION,
    VELOCITY_PERMUTATION,
    LatentLayout,
)
from .denoiser_weights import (
    HEAD_DIM,
    HEADS,
    HIDDEN,
    TEXT_INPUT,
    controlnet_shapes,
    transformer_shapes,
    validate_tensors,
)
from .quantization import denoiser_quantization


class _Graph:
    def __init__(self, trt, network, *, fp32_compute=False, quant=None):
        self.trt = trt
        self.network = network
        self.host_weights = []
        self.compute_dtype = trt.float32 if fp32_compute else trt.bfloat16
        # Quantized projections by Diffusers name (``quantization.QuantContext``) or None.
        self.quant = quant

    def constant(self, value, *, bf16=False):
        dtype = np.uint16 if bf16 else np.float32
        array = np.ascontiguousarray(value, dtype=dtype)
        weights = array
        if bf16:
            weights = self.trt.Weights(self.trt.bfloat16, array.ctypes.data, array.size)
        self.host_weights.append(array)
        return self.network.add_constant(array.shape, weights).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def fp32(self, tensor):
        return self.cast(tensor, self.trt.float32)

    def compute(self, tensor):
        return self.cast(tensor, self.compute_dtype)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def binary(self, op, left, right):
        operation = getattr(self.trt.ElementWiseOperation, op)
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def unary(self, op, tensor):
        return self.network.add_unary(tensor, getattr(self.trt.UnaryOperation, op)).get_output(0)

    def reduce_last(self, op, tensor):
        operation = getattr(self.trt.ReduceOperation, op)
        return self.network.add_reduce(
            tensor, operation, 1 << (len(tensor.shape) - 1), True
        ).get_output(0)

    def shape(self, tensor, dimensions, permutation=None):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dimensions
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def cut_last(self, tensor, start, size):
        shape = tuple(tensor.shape)
        return self.network.add_slice(
            tensor, (0,) * (len(shape) - 1) + (start,), (*shape[:-1], size), (1,) * len(shape)
        ).get_output(0)

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def weight(self, handle, key, width=None):
        import torch

        tensor = handle.get_tensor(key)
        if width is not None:
            # The first 16 channels contain latents. All mask and padding channels are zero.
            tensor = tensor[:, :width]
        return tensor.contiguous().view(torch.uint16).numpy()

    def linear(self, tensor, handle, prefix, *, bias=False, input_width=None):
        if self.quant is not None and self.quant.quantized(prefix):
            if bias or input_width is not None:
                raise ValueError(f"Cosmos Transfer2.5 cannot quantize projection {prefix}")
            return self.quant.linear(self, tensor, self.weight(handle, f"{prefix}.weight"), prefix)
        weight = self.constant(self.weight(handle, f"{prefix}.weight", input_width), bf16=True)
        tensor, weight = self.compute(tensor), self.compute(weight)
        if bias:
            tensor, weight = self.fp32(tensor), self.fp32(weight)
        result = self.network.add_matrix_multiply(
            tensor, self.trt.MatrixOperation.NONE, weight, self.trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias:
            offset = self.constant(self.weight(handle, f"{prefix}.bias")[None, :], bf16=True)
            result = self.binary("SUM", result, self.fp32(offset))
        return self.compute(result)

    def normalize(self, tensor, *, center=False, weight=None, round_before_weight=False, eps=1e-6):
        value = self.fp32(tensor)
        rank = len(value.shape)
        scale = self.binary(
            "MAX", self.reduce_last("MAX", self.unary("ABS", value)), self.scalar(1.0, rank)
        )
        value = self.binary("DIV", value, scale)
        if center:
            value = self.binary("SUB", value, self.reduce_last("AVG", value))
        variance = self.reduce_last("AVG", self.binary("PROD", value, value))
        epsilon = self.scalar(eps, rank)
        epsilon = self.binary("DIV", self.binary("DIV", epsilon, scale), scale)
        variance = self.binary("SUM", variance, epsilon)
        denominator = self.unary("SQRT", variance)
        denominator = self.binary("MAX", denominator, self.scalar(np.finfo(np.float32).tiny, rank))
        output = self.binary("DIV", value, denominator)
        if weight is not None:
            gamma = self.constant(weight.reshape((1,) * (rank - 1) + (-1,)), bf16=True)
            if round_before_weight:
                output = self.fp32(self.compute(output))
            output = self.binary("PROD", output, self.fp32(gamma))
        return self.compute(output)

    def gelu(self, tensor):
        layer = self.network.add_activation(self.fp32(tensor), self.trt.ActivationType.GELU_ERF)
        return self.compute(layer.get_output(0))

    def silu(self, tensor):
        value = self.fp32(tensor)
        sigmoid = self.network.add_activation(value, self.trt.ActivationType.SIGMOID).get_output(0)
        return self.compute(self.binary("PROD", sigmoid, value))

    def add(self, left, right):
        return self.compute(self.binary("SUM", self.fp32(left), self.fp32(right)))

    def round_finite(self, value):
        rounded = self.fp32(self.compute(value))
        return self.select(self.unary("ISINF", rounded), value, rounded)

    def select(self, condition, yes, no):
        return self.network.add_select(condition, yes, no).get_output(0)

    def gated_add(self, left, gate, update):
        scaled = self.binary("PROD", self.fp32(gate), self.fp32(update))
        return self.compute(self.binary("SUM", self.fp32(left), self.round_finite(scaled)))

    def patch(self, tensor, layout):
        shaped = self.shape(tensor, layout.patch_input(16), PATCH_INPUT_PERMUTATION)
        return self.shape(shaped, layout.patch_rows(16))

    def apply_rope(self, tensor, rotary, *, round_products=False):
        cosine, sine = rotary
        value = self.fp32(tensor)
        half = HEAD_DIM // 2
        lower = self.cut_last(value, 0, half)
        upper = self.cut_last(value, half, half)
        rotated = self.concat([self.unary("NEG", upper), lower], axis=3)
        if round_products:
            cosine, sine = (self.fp32(self.compute(factor)) for factor in (cosine, sine))
        direct = self.binary("PROD", value, cosine)
        twisted = self.binary("PROD", rotated, sine)
        if round_products:
            direct, twisted = (self.fp32(self.compute(product)) for product in (direct, twisted))
        return self.compute(self.binary("SUM", direct, twisted))

    def heads(self, tensor):
        return self.shape(tensor, (1, -1, HEADS, HEAD_DIM), (0, 2, 1, 3))

    def attention(self, rows, context, handle, prefix, *, rotary=None, image=None):
        query = self.heads(self.linear(rows, handle, f"{prefix}.to_q"))
        key = self.heads(self.linear(context, handle, f"{prefix}.to_k"))
        value = self.heads(self.linear(context, handle, f"{prefix}.to_v"))
        # Diffusers Attention uses 1e-5 for Q/K RMSNorm, independently of the
        # 1e-6 normalization in the time embedding and adaptive layer norms.
        query = self.normalize(
            query, weight=self.weight(handle, f"{prefix}.norm_q.weight"), eps=1e-5
        )
        key = self.normalize(key, weight=self.weight(handle, f"{prefix}.norm_k.weight"), eps=1e-5)
        if rotary is not None:
            query = self.apply_rope(query, rotary)
            key = self.apply_rope(key, rotary)
        scale = self.scalar(HEAD_DIM**-0.5, 4)
        query = self.binary("PROD", self.fp32(query), scale)
        # TensorRT may materialize scores for FP32 attention. Keep the precise
        # path for compact profiles without allocating a quadratic long-video buffer.
        scores_bytes = query.shape[2] * key.shape[2] * HEADS * np.dtype(np.float32).itemsize
        if scores_bytes <= 256 << 20:
            key, value = self.fp32(key), self.fp32(value)
        else:
            query = self.compute(query)
        layer = self.network.add_attention(
            query, key, value, self.trt.AttentionNormalizationOp.SOFTMAX, False
        )
        if layer is None:
            raise RuntimeError(f"Unable to create Cosmos attention for {prefix}")
        layer.decomposable = True
        result = self.shape(
            self.compute(layer.get_output(0)), (1, HEADS, -1, HEAD_DIM), (0, 2, 1, 3)
        )
        result = self.shape(result, (-1, HIDDEN))
        if image is not None:
            # Transfer supplies zero image tokens. After projection their values
            # are identical, so image attention reduces to one broadcast value.
            result = self.add(result, self.linear(image, handle, f"{prefix}.v_img"))
        return self.linear(result, handle, f"{prefix}.to_out.0")

    def conditioning(self, handle, timestep, prompt):
        frequency = self.constant(timestep_frequencies())
        timestep = self.fp32(self.compute(timestep))
        theta = self.binary("PROD", timestep, frequency)
        features = self.compute(
            self.concat([self.unary("COS", theta), self.unary("SIN", theta)], axis=1)
        )
        time = self.linear(features, handle, "time_embed.t_embedder.linear_1")
        time = self.linear(self.silu(time), handle, "time_embed.t_embedder.linear_2")
        step = self.normalize(features, weight=self.weight(handle, "time_embed.norm.weight"))
        text = self.gelu(self.linear(prompt, handle, "crossattn_proj.0", bias=True))
        image_bias = self.constant(
            self.weight(handle, "img_context_proj.0.bias")[None, :], bf16=True
        )
        image = self.gelu(image_bias)
        return self.silu(step), time, text, image

    def adaptive_norm(self, rows, step, time, handle, prefix, *, with_gate):
        modulation = self.linear(step, handle, f"{prefix}.linear_1")
        modulation = self.linear(modulation, handle, f"{prefix}.linear_2")
        if not with_gate:
            time = self.cut_last(time, 0, 2 * HIDDEN)
        modulation = self.add(modulation, time)
        shift = self.fp32(self.cut_last(modulation, 0, HIDDEN))
        scale = self.fp32(self.cut_last(modulation, HIDDEN, HIDDEN))
        factor = self.round_finite(self.binary("SUM", self.scalar(1.0, 2), scale))
        norm = self.fp32(self.normalize(rows, center=True))
        scaled = self.round_finite(self.binary("PROD", norm, factor))
        shifted = self.binary("SUM", scaled, shift)
        gate = self.cut_last(modulation, 2 * HIDDEN, HIDDEN) if with_gate else None
        return self.compute(shifted), gate

    def block(self, rows, handle, prefix, conditioning, rotary):
        step, time, text, image = conditioning
        norm, gate = self.adaptive_norm(rows, step, time, handle, f"{prefix}.norm1", with_gate=True)
        attn = self.attention(norm, norm, handle, f"{prefix}.attn1", rotary=rotary)
        rows = self.gated_add(rows, gate, attn)
        norm, gate = self.adaptive_norm(rows, step, time, handle, f"{prefix}.norm2", with_gate=True)
        attn = self.attention(norm, text, handle, f"{prefix}.attn2", image=image)
        rows = self.gated_add(rows, gate, attn)
        norm, gate = self.adaptive_norm(rows, step, time, handle, f"{prefix}.norm3", with_gate=True)
        ff = self.gelu(self.linear(norm, handle, f"{prefix}.ff.net.0.proj"))
        ff = self.linear(ff, handle, f"{prefix}.ff.net.2")
        return self.gated_add(rows, gate, ff)


def _validate(shapes, handle):
    metadata = {}
    for key in handle.keys():
        tensor = handle.get_slice(key)
        metadata[key] = (tuple(tensor.get_shape()), tensor.get_dtype())
    validate_tensors(shapes, metadata)


def build_denoiser(
    transformer_path: Path,
    controlnet_path: Path,
    layout: LatentLayout,
    *,
    verbose: bool,
    fp32_compute: bool = False,
    quantization: str | None = None,
) -> bytes:
    """Compile one conditional velocity evaluation at fixed batch-one latent geometry.

    ``quantization="fp8"`` quantizes the recipe projections of
    ``quantization.py`` (BF16 compute only).
    """
    if quantization is not None and fp32_compute:
        raise ValueError("Cosmos Transfer2.5 quantization requires the BF16 profile")
    import tensorrt as trt
    from safetensors import safe_open

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 32 << 30)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(trt, network, fp32_compute=fp32_compute)

    latents = network.add_input("latents", graph.compute_dtype, layout.velocity_shape)
    controls = network.add_input("controls", graph.compute_dtype, layout.velocity_shape)
    sigma = network.add_input("sigma", trt.float32, (1, 1))
    prompt = network.add_input("prompt_hidden_states", graph.compute_dtype, (512, TEXT_INPUT))
    rotary = tuple(graph.constant(values) for values in rotary_tables(layout))
    latent_patches = graph.patch(latents, layout)
    edge_patches = graph.patch(controls, layout)

    with (
        safe_open(transformer_path, framework="pt", device="cpu") as transformer,
        safe_open(controlnet_path, framework="pt", device="cpu") as controlnet,
    ):
        _validate(transformer_shapes(), transformer)
        _validate(controlnet_shapes(), controlnet)
        if quantization is not None:
            graph.quant = denoiser_quantization(transformer, controlnet, quantization)
            graph.quant.configure(config)
        condition = graph.conditioning(controlnet, sigma, prompt)
        base = graph.linear(latent_patches, controlnet, "patch_embed_base.proj", input_width=64)
        control = graph.linear(edge_patches, controlnet, "patch_embed.proj", input_width=64)
        control = graph.add(
            graph.linear(control, controlnet, "control_blocks.0.before_proj", bias=True), base
        )
        residuals = {}
        for index, target in enumerate(CONTROL_RESIDUAL_BLOCKS):
            prefix = f"control_blocks.{index}"
            control = graph.block(control, controlnet, prefix, condition, rotary)
            residuals[target] = graph.linear(control, controlnet, f"{prefix}.after_proj", bias=True)

        condition = graph.conditioning(transformer, sigma, prompt)
        hidden = graph.linear(latent_patches, transformer, "patch_embed.proj", input_width=64)
        for index in range(28):
            hidden = graph.block(
                hidden, transformer, f"transformer_blocks.{index}", condition, rotary
            )
            if index in residuals:
                hidden = graph.add(hidden, residuals[index])
        step, time, _, _ = condition
        hidden, _ = graph.adaptive_norm(
            hidden, step, time, transformer, "norm_out", with_gate=False
        )
        output = graph.linear(hidden, transformer, "proj_out")
        output = graph.shape(output, layout.velocity_rows, VELOCITY_PERMUTATION)
        output = graph.shape(output, layout.velocity_shape)
        output.name = "velocity"
        network.mark_output(output)

        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT failed to build the Cosmos Transfer2.5 Edge denoiser")
        return bytes(plan)
