# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a ViTPose bundle: one engine from the crop's pixel values to the keypoint heatmaps.

`VitPoseForPoseEstimation` with the simple decoder: the patch convolution (padding 2) plus the position table without
its class row (there is no class token, and row 0 is added to every patch), the pre-norm ViT layers, the final layer
norm, then ReLU, bilinear upsampling and a 3 x 3 convolution to one heatmap per keypoint. Cropping, normalization
and the keypoint decoding run in the native runtime (runtime/image_ops.cpp).

Precision: fp16 (the default) runs the encoder layers in float16; the patch embedding, the position table, the
layer-norm statistics, the final layer norm and the heatmap head stay float32, and the engine I/O is float32.
fp32 runs every layer in float32 with TF32 off. ``--quantization fp8`` routes the encoder projections through FP8
Q/DQ (see quantization.py).
"""

from __future__ import annotations

from pathlib import Path

from . import config as config_module
from . import weights as weights_module
from .config import VitPoseConfig
from .quantization import make_quant_context

_TASK = "image_text_to_points"
INPUT = "pixel_values"
OUTPUT = "heatmaps"


_PRECISIONS = ("fp16", "fp32")
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def _layers(network, tokens, weights, cfg: VitPoseConfig, quant=None):
    from . import graph as g

    def project(rows, name: str):
        """One projection ``name`` (checkpoint name without ``.weight``), FP8 when ``quant`` says so."""
        weight = weights[f"{name}.weight"]
        matmul = None
        if quant is not None and quant.should_quantize(name):

            def matmul(net, x):
                return quant.matmul(net, x, name, weight)

        return g.linear(network, rows, weight, weights[f"{name}.bias"], matmul=matmul)

    for index in range(cfg.num_layers):
        prefix = f"backbone.encoder.layer.{index}"

        def tensor(name: str):
            return weights[f"{prefix}.{name}"]

        normed = g.layer_norm(
            network,
            tokens,
            tensor("layernorm_before.weight"),
            tensor("layernorm_before.bias"),
            cfg.layer_norm_eps,
        )
        query, key, value = (
            project(normed, f"{prefix}.attention.attention.{name}")
            for name in ("query", "key", "value")
        )
        context = g.attention(
            network, query, key, value, heads=cfg.num_heads, head_dim=cfg.head_dim
        )
        attended = project(context, f"{prefix}.attention.output.dense")
        tokens = g.add(network, attended, tokens)
        normed = g.layer_norm(
            network,
            tokens,
            tensor("layernorm_after.weight"),
            tensor("layernorm_after.bias"),
            cfg.layer_norm_eps,
        )
        inner = g.gelu(network, project(normed, f"{prefix}.mlp.fc1"))
        tokens = g.add(network, project(inner, f"{prefix}.mlp.fc2"), tokens)
    return tokens


def build_engine(
    weights, cfg: VitPoseConfig, *, verbose: bool = False, precision: str = "fp32", quant_ctx=None
) -> bytes:
    import tensorrt as trt

    from . import graph as g

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input(INPUT, trt.float32, (1, 3, cfg.image_height, cfg.image_width))

    rows, columns = cfg.grid
    width = cfg.hidden_size
    patches = g.conv2d(
        network,
        pixels,
        weights["backbone.embeddings.patch_embeddings.projection.weight"],
        weights["backbone.embeddings.patch_embeddings.projection.bias"],
        stride=(cfg.patch_height, cfg.patch_width),
        padding=(config_module.PATCH_PADDING, config_module.PATCH_PADDING),
    )
    flat = network.add_shuffle(patches)
    flat.reshape_dims = (width, rows * columns)
    flat.second_transpose = (1, 0)
    # embeddings + position_embeddings[:, 1:] + position_embeddings[:, :1], in that order.
    table = weights["backbone.embeddings.position_embeddings"].reshape(rows * columns + 1, width)
    tokens = g.add(network, flat.get_output(0), g.constant(network, table[1:]))
    tokens = g.add(network, tokens, g.constant(network, table[:1]))

    if precision not in _PRECISIONS:
        raise NotImplementedError(
            f"vitpose builds {' or '.join(_PRECISIONS)}, got precision={precision}"
        )
    tokens = g.cast(network, tokens, trt.float16 if precision == "fp16" else trt.float32)
    tokens = _layers(network, tokens, weights, cfg, quant_ctx)
    # The final layer norm writes float32: the head runs in float32 at every precision.
    tokens = g.cast(network, tokens, trt.float32)
    tokens = g.layer_norm(
        network,
        tokens,
        weights["backbone.layernorm.weight"],
        weights["backbone.layernorm.bias"],
        cfg.layer_norm_eps,
    )
    grid = network.add_shuffle(tokens)
    grid.first_transpose = (1, 0)
    grid.reshape_dims = (1, width, rows, columns)
    features = network.add_activation(grid.get_output(0), trt.ActivationType.RELU).get_output(0)
    features = g.upsample_bilinear(network, features, cfg.scale_factor)
    heatmaps = g.conv2d(
        network,
        features,
        weights["head.conv.weight"],
        weights["head.conv.bias"],
        stride=(1, 1),
        padding=(1, 1),
    )
    heatmaps.name = OUTPUT
    network.mark_output(heatmaps)
    expected = (1, cfg.num_keypoints, *cfg.heatmap_size)
    if tuple(heatmaps.shape) != expected or heatmaps.dtype != trt.float32:
        raise RuntimeError(
            f"vitpose heatmaps are {tuple(heatmaps.shape)} {heatmaps.dtype}, expected {expected} float32"
        )

    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    # The checkpoint and the reference are float32; TF32 would round every product to 10 mantissa bits.
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(
            builder_config, "all_build_routes", ""
        ):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            builder_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("vitpose engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build one ViTPose bundle for `image_text_to_points`; every build option it does not consume is rejected."""

    if request.task != _TASK:
        raise ValueError(f"vitpose supports only task={_TASK}")
    if request.backend != "trt":
        raise ValueError("vitpose supports only backend=trt")
    precision = str(request.precision).lower()
    if precision not in _PRECISIONS:
        raise NotImplementedError(f"vitpose builds fp16 or fp32, got precision={precision}")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(
            f"vitpose supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError("vitpose does not support mixed-precision layers")
    if request.max_batch_size != 1:
        raise NotImplementedError("vitpose crops one person per run (max_batch_size=1)")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("vitpose does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("vitpose does not support context parallelism")
    if request.dynamic_kv_cache:
        raise NotImplementedError("vitpose does not support dynamic_kv_cache")
    if request.video_num_frames is not None:
        raise NotImplementedError("vitpose does not support video_num_frames")
    if request.max_sequence_length is not None:
        raise NotImplementedError(
            "vitpose takes its token count from the crop size; max_sequence_length is not used"
        )
    if request.mtp_seq_len is not None:
        raise NotImplementedError("vitpose does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("vitpose does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    cfg = config_module.resolve(model_dir, weights_module.read_header(model_dir))
    for value, expected, name in (
        (request.image_height, cfg.image_height, "image_height"),
        (request.image_width, cfg.image_width, "image_width"),
    ):
        if value is not None and value != expected:
            raise NotImplementedError(
                f"vitpose crops at its processor size {cfg.image_height}x{cfg.image_width}; {name}={value} is not supported"
            )
    weights = weights_module.load(model_dir, cfg)
    # fp8: the encoder projections are quantized from the original checkpoint while the graph is built, with the
    # stored activation scales. FP8 weights are never stored.
    quant_ctx = make_quant_context(weights, cfg, "fp8") if request.quantization == "fp8" else None
    plan = build_engine(
        weights, cfg, verbose=bool(request.verbose), precision=precision, quant_ctx=quant_ctx
    )
    writer.set_header(family="vitpose", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", config_module.runtime_metadata(cfg))
