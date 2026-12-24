# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an EoMT semantic-segmentation bundle.

One strongly typed TensorRT engine (fp16 by default, or fp32; float32 input and output) maps the
preprocessed padded square image to the per-class semantic scores computed before unpadding and
the final resize to the original image resolution. The native runtime owns the fast-processor
preprocessing (aspect-preserving uint8 antialiased bilinear resize, bottom-right zero padding,
fused normalization), unpadding, bilinear resize to the original resolution, and argmax.
"""

from __future__ import annotations

from pathlib import Path

from . import config as config_module
from . import weights as weights_module
from .config import EomtConfig

_TASK = "image_to_semantic_segmentation"

# Build precisions. fp16 (the default) keeps float32 engine I/O, embeddings, the residual stream,
# layer-norm statistics, the attention mask and the score composition (graph.py).
PRECISIONS = ("fp16", "fp32")


def _build_engine(weights, config: EomtConfig, *, verbose: bool, precision: str = "fp16") -> bytes:
    import tensorrt as trt

    from .graph import build_network

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, config.image_size, config.image_size)
    )
    # Keep GraphBuilder alive until serialization finishes so every trt.Weights buffer stays valid.
    work = {"fp16": trt.float16, "fp32": trt.float32}[precision]
    graph_holder, scores = build_network(network, pixels, weights, config, work)
    scores.name = "semantic_scores"
    network.mark_output(scores)

    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, builder_config)
    del graph_holder
    if plan is None:
        raise RuntimeError("eomt engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build one EoMT bundle for `image_to_semantic_segmentation`."""

    if request.task != _TASK:
        raise ValueError(f"eomt supports only task={_TASK}")
    if request.backend != "trt":
        raise ValueError("eomt supports only backend=trt")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise ValueError(f"eomt builds fp16 or fp32, got precision={precision}")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("eomt does not support quantization")
    if request.fp32_layers:
        raise NotImplementedError("eomt does not support mixed-precision layers")
    if request.max_batch_size != 1:
        raise NotImplementedError("eomt builds one image per run (max_batch_size=1)")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("eomt does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("eomt does not support context parallelism")
    if request.dynamic_kv_cache:
        raise NotImplementedError("eomt does not support dynamic_kv_cache")
    if request.video_num_frames is not None:
        raise NotImplementedError("eomt does not support video_num_frames")
    if request.max_sequence_length not in {None, 1}:
        raise NotImplementedError("eomt has no sequence length to configure")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("eomt does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("eomt does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = config_module.load(model_dir)
    for value, name in (
        (request.image_height, "image_height"),
        (request.image_width, "image_width"),
    ):
        if value is not None and value != config.image_size:
            raise NotImplementedError(
                f"eomt builds at its square processor size {config.image_size}x{config.image_size}; "
                f"{name}={value} is not supported"
            )
    plan = _build_engine(
        weights_module.load(model_dir, config),
        config,
        verbose=bool(request.verbose),
        precision=precision,
    )

    writer.set_header(family="eomt", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "input_height": config.image_size,
            "input_width": config.image_size,
            "shortest_edge": config.shortest_edge,
            "longest_edge": config.longest_edge,
            "score_height": config.image_size,
            "score_width": config.image_size,
            "num_classes": config.num_labels,
            "rescale_factor": config.rescale_factor,
            "image_mean": list(config.image_mean),
            "image_std": list(config.image_std),
            "labels": list(config.labels),
        },
    )
