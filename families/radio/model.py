# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the C-RADIO tensor and summary heads in one strongly typed TensorRT network.

fp16 (the default) runs the projections, the attention, the GELU and the MLP norm output in
float16. The residual stream, the layer-norm statistics, the input conditioning, the patch
convolution and the position table stay float32, and the engine input and outputs are float32
at every precision, so the runtime is the same. TensorRT picks fp16-accumulating GEMM kernels
for many projections; with a float16 residual stream, 2 of 4 builds were 4.2% off the
reference on the pooled features of 1 of 128 COCO images, against at most 0.9% with the
float32 residual stream (4 of 4 builds, same speed). The largest activation, the residual
stream of the last blocks, is 731 on the reference (64 ImageNet images plus flat and noise
images). fp32 keeps the float32 engine with TF32 off.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from . import checkpoint as ckpt
from .support import TASKS

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


PRECISIONS = ("fp16", "fp32")


def build_engine(weights: dict, *, verbose: bool, precision: str = "fp32", quant=None) -> bytes:
    """Serialize the engine; ``quant`` (a ``RadioQuantContext``) makes its projections FP8."""
    from . import graph as g

    if precision not in PRECISIONS:
        raise ValueError(f"radio builds {' or '.join(PRECISIONS)}, got {precision!r}")
    with g.constant_buffers():
        return _build_engine(weights, verbose=verbose, precision=precision, quant=quant)


def _build_engine(weights: dict, *, verbose: bool, precision: str, quant) -> bytes:
    import tensorrt as trt

    from . import graph as g

    work = trt.float16 if precision == "fp16" else trt.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width = ckpt.HIDDEN
    patch = ckpt.PATCH_SIZE
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, ckpt.IMAGE_SIZE, ckpt.IMAGE_SIZE)
    )
    if pixels is None:
        raise RuntimeError("TensorRT rejected the C-RADIO input")
    mean = g.add_constant(network, (1, 3, 1, 1), weights["input_conditioner.norm_mean"])
    std = g.add_constant(network, (1, 3, 1, 1), weights["input_conditioner.norm_std"])
    centered = g.output(network.add_elementwise(pixels, mean, trt.ElementWiseOperation.SUB))
    normalized = g.output(network.add_elementwise(centered, std, trt.ElementWiseOperation.DIV))

    prefix = "model.patch_generator."
    projection = weights[prefix + "embedder.weight"].reshape(width, 3, patch, patch)
    spatial = g.add_conv2d(network, normalized, projection, stride=(patch, patch))
    patches = network.add_shuffle(spatial)
    if patches is None:
        raise RuntimeError("TensorRT rejected the C-RADIO patch reshape")
    patches.reshape_dims = (width, ckpt.PATCH_TOKENS)
    patches.second_transpose = (1, 0)
    position = g.add_constant(network, (ckpt.PATCH_TOKENS, width), weights[prefix + "pos_embed"])
    tokens = g.add_sum(network, g.output(patches), position)
    prefix_tokens = g.add_constant(
        network, (ckpt.PREFIX_TOKENS, width), weights[prefix + "cls_token.token"]
    )
    concat = network.add_concatenation([prefix_tokens, tokens])
    if concat is None:
        raise RuntimeError("TensorRT rejected the C-RADIO prefix concatenation")
    concat.axis = 0
    # The residual stream stays float32; the blocks' branches run in the work precision.
    hidden = g.output(concat)

    def linear(inp, name, weight, bias):
        matmul = None if quant is None else quant.matmul(name, weight)
        return g.add_linear(network, inp, weight, bias, matmul=matmul)

    for index in range(ckpt.LAYERS):
        block = f"model.blocks.{index}."
        normed = g.add_layer_norm(
            network, hidden, weights[block + "norm1.weight"], weights[block + "norm1.bias"], 1e-6
        )
        normed = g.add_cast(network, normed, work)
        qkv_weight = weights[block + "attn.qkv.weight"].reshape(3, width, width)
        qkv_bias = weights[block + "attn.qkv.bias"].reshape(3, width)
        qkv = [
            linear(normed, block + "attn.qkv", w, b)
            for w, b in zip(qkv_weight, qkv_bias, strict=True)
        ]
        attn = g.add_attention(network, *qkv, num_heads=ckpt.HEADS, head_dim=width // ckpt.HEADS)
        attn = linear(
            attn,
            block + "attn.proj",
            weights[block + "attn.proj.weight"],
            weights[block + "attn.proj.bias"],
        )
        hidden = g.add_sum(network, hidden, g.add_cast(network, attn, trt.float32))
        normed = g.add_layer_norm(
            network, hidden, weights[block + "norm2.weight"], weights[block + "norm2.bias"], 1e-6
        )
        normed = g.add_cast(network, normed, work)
        expanded = linear(
            normed,
            block + "mlp.fc1",
            weights[block + "mlp.fc1.weight"],
            weights[block + "mlp.fc1.bias"],
        )
        activated = g.add_gelu(network, expanded)
        mlp = g.add_layer_norm(
            network,
            activated,
            weights[block + "mlp.norm.weight"],
            weights[block + "mlp.norm.bias"],
            1e-5,
        )
        mlp = linear(
            mlp,
            block + "mlp.fc2",
            weights[block + "mlp.fc2.weight"],
            weights[block + "mlp.fc2.bias"],
        )
        hidden = g.add_sum(network, hidden, g.add_cast(network, mlp, trt.float32))

    patches_output = g.output(
        network.add_slice(hidden, (ckpt.PREFIX_TOKENS, 0), (ckpt.PATCH_TOKENS, width), (1, 1))
    )
    patches_output.name = "patch_features"
    network.mark_output(patches_output)
    summary = g.output(
        network.add_slice(hidden, (0, 0), (len(ckpt.SUMMARY_INDICES), width), (1, 1))
    )
    summary.name = "summary_features"
    network.mark_output(summary)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the C-RADIO engine")
    return bytes(plan)


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("radio does not support dynamic_kv_cache")
    if (
        request.task not in TASKS
        or request.precision.lower() not in PRECISIONS
        or request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Unsupported C-RADIO build option")
    if request.image_height not in (None, ckpt.IMAGE_SIZE) or request.image_width not in (
        None,
        ckpt.IMAGE_SIZE,
    ):
        raise ValueError("C-RADIO expects its preferred 432x432 image size")
    precision = request.precision.lower()
    quant = None
    if request.quantization == "fp8":
        if precision != "fp16":
            # The FP8 scales and the measurements are for the fp16 graph.
            raise ValueError(f"radio fp8 builds fp16 only; got precision {precision}")
    weights = ckpt.load_checkpoint(Path(request.model_dir))
    if request.quantization == "fp8":
        from .quantization import make_quant_context, scale_key

        key = scale_key(ckpt.HIDDEN, ckpt.LAYERS, ckpt.MLP_WIDTH, ckpt.HEADS, ckpt.IMAGE_SIZE)
        quant = make_quant_context(weights, key, ckpt.LAYERS, "fp8")
    plan = build_engine(weights, verbose=bool(request.verbose), precision=precision, quant=quant)
    writer.set_header(family="radio", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
