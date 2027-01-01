# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an I-JEPA image feature extractor bundle as one strongly typed TensorRT network."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import load_weights, read_metadata

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

SUPPORTED_TASKS = (
    "image_to_token_and_pooled_features",
    "image_to_token_features",
    "image_to_pooled_features",
)


def build_engine(
    weights: dict,
    cfg: dict,
    *,
    precision: str = "fp16",
    quant_ctx=None,
    verbose: bool = False,
) -> bytes:
    """Build the I-JEPA encoder plan.

    ``precision="fp32"`` runs every layer in FP32 (TF32 off). ``precision="fp16"`` runs the
    projections and the attention in fp16; the pixel input, the patch embedding, the residual
    stream, every layer norm, GELU and the output stay FP32. ``quant_ctx`` (fp16 only) routes
    the quantized projections through FP8 Quantize / Dequantize.
    """
    import tensorrt as trt

    from . import graph as g

    if precision not in ("fp32", "fp16"):
        raise ValueError(f"ijepa supports precision fp16 or fp32, got {precision!r}")
    if quant_ctx is not None and precision != "fp16":
        raise ValueError("ijepa FP8 quantization requires fp16 precision")
    compute = trt.float16 if precision == "fp16" else trt.float32

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant_ctx is not None:
        quant_ctx.configure_build(config)

    image_h = cfg["input_image_h"]
    image_w = cfg["input_image_w"]
    patch_h = cfg["patch_h"]
    patch_w = cfg["patch_w"]
    num_patches = cfg["num_patches"]
    hidden_size = cfg["hidden_size"]
    num_heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["layer_norm_eps"]
    qkv_bias = cfg["qkv_bias"]

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, image_h, image_w))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the I-JEPA pixel_values input")

    patches = g.add_conv2d(
        network,
        pixels,
        weights["embeddings.patch_embeddings.projection.weight"],
        weights["embeddings.patch_embeddings.projection.bias"],
        stride=(patch_h, patch_w),
    )
    flat = network.add_shuffle(patches)
    if flat is None:
        raise RuntimeError("TensorRT rejected I-JEPA patch flatten")
    flat.reshape_dims = (hidden_size, num_patches)
    flat.second_transpose = (1, 0)
    hidden = g.output(flat)

    pos = g.add_constant(
        network,
        (num_patches, hidden_size),
        weights["embeddings.position_embeddings"],
    )
    hidden = g.add_sum(network, hidden, pos)

    def layer_norm(x, name):
        normed = g.add_layer_norm(
            network,
            x,
            weights[f"{name}.weight"],
            weights[f"{name}.bias"],
            eps,
        )
        return g.add_cast(network, normed, compute)

    def linear(x, name, bias=True):
        bias_values = weights[f"{name}.bias"] if bias else None
        if quant_ctx is not None and quant_ctx.should_quantize(name):
            out = quant_ctx.matmul(network, x, name)
            return out if bias_values is None else g.add_bias(network, out, bias_values)
        return g.add_linear(network, x, weights[f"{name}.weight"], bias_values)

    def quantized_input(x, names):
        """Quantize / Dequantize ``x`` when one of ``names`` is FP8, else ``x`` unchanged."""
        if quant_ctx is None:
            return x
        dequantized = quant_ctx.quantize_input(network, x, names)
        return x if dequantized is None else dequantized

    def residual_add(x, update):
        return g.add_sum(network, x, g.add_cast(network, update, trt.float32))

    for index in range(cfg["num_hidden_layers"]):
        layer = f"encoder.layer.{index}"
        attn_prefix = f"{layer}.attention.attention"
        qkv_names = [f"{attn_prefix}.{proj}" for proj in ("query", "key", "value")]

        # Query, key and value share one input Quantize (the largest of their input scales).
        normed = quantized_input(layer_norm(hidden, f"{layer}.layernorm_before"), qkv_names)
        qkv = [linear(normed, name, bias=qkv_bias) for name in qkv_names]
        attn = g.add_attention(network, *qkv, num_heads=num_heads, head_dim=head_dim)
        out_name = f"{layer}.attention.output.dense"
        attn = linear(quantized_input(attn, [out_name]), out_name)
        hidden = residual_add(hidden, attn)

        fc1 = f"{layer}.intermediate.dense"
        fc2 = f"{layer}.output.dense"
        normed = quantized_input(layer_norm(hidden, f"{layer}.layernorm_after"), [fc1])
        mlp = g.add_gelu(network, linear(normed, fc1))
        mlp = linear(quantized_input(mlp, [fc2]), fc2)
        hidden = residual_add(hidden, mlp)

    hidden = g.add_layer_norm(
        network,
        hidden,
        weights["layernorm.weight"],
        weights["layernorm.bias"],
        eps,
    )
    if tuple(hidden.shape) != (num_patches, hidden_size):
        raise RuntimeError(
            f"Unexpected I-JEPA output shape {tuple(hidden.shape)}; expected {(num_patches, hidden_size)}"
        )
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the I-JEPA engine")
    return bytes(plan)


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("ijepa does not support dynamic_kv_cache")
    if request.task not in SUPPORTED_TASKS:
        raise ValueError(f"ijepa supports only tasks {SUPPORTED_TASKS}, got {request.task!r}")
    precision = request.precision.lower()
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"ijepa supports precision fp16 or fp32, got {request.precision!r}")
    quantization = (request.quantization or "none").lower()
    if quantization not in ("none", "fp8"):
        raise ValueError(f"ijepa supports quantization none or fp8, got {request.quantization!r}")
    if quantization == "fp8" and precision != "fp16":
        raise ValueError("ijepa FP8 quantization requires --precision fp16")
    if (
        request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Unsupported I-JEPA build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ijepa does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    cfg = read_metadata(model_dir)
    if request.image_height not in (None, cfg["input_image_h"]) or request.image_width not in (
        None,
        cfg["input_image_w"],
    ):
        raise ValueError(
            f"ijepa input size is fixed at {cfg['input_image_h']}x{cfg['input_image_w']}"
        )

    weights = load_weights(model_dir, cfg)
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import build_quant_context

        quant_ctx, _ = build_quant_context(cfg, weights, quantization)
    plan = build_engine(
        weights, cfg, precision=precision, quant_ctx=quant_ctx, verbose=bool(request.verbose)
    )

    writer.set_header(family="ijepa", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": cfg["input_image_h"],
            "input_image_w": cfg["input_image_w"],
            "patch_h": cfg["patch_h"],
            "patch_w": cfg["patch_w"],
            "grid_rows": cfg["grid_rows"],
            "grid_cols": cfg["grid_cols"],
            "hidden_size": cfg["hidden_size"],
            "image_mean": cfg["image_mean"],
            "image_std": cfg["image_std"],
            "rescale_factor": cfg["rescale_factor"],
            "resample": cfg["resample"],
        },
    )
