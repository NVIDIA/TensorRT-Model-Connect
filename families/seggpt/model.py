# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU SegGPT ViT Large semantic segmentation bundle."""

from pathlib import Path

from . import checkpoint
from .support import TASK

# fp16 runs the encoder, the feature merge and the decoder in float16 (see graph.py).
PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    if (request.task, request.backend) != (TASK, "trt") or request.precision not in PRECISIONS:
        raise ValueError(
            "SegGPT requires exemplar semantic segmentation with fp16 or fp32 TensorRT"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SegGPT supports batch size one on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("seggpt does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("seggpt does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.video_num_frames is not None
        or request.max_sequence_length not in (None, 1)
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.image_height not in (None, checkpoint.CANVAS_HEIGHT // 2)
        or request.image_width not in (None, checkpoint.CANVAS_WIDTH)
    ):
        raise ValueError("build options are outside SegGPT's fixed image profile")

    import tensorrt as trt

    from .graph import build_network

    model_dir = Path(request.model_dir)
    checkpoint.load_configuration(model_dir)
    weights = checkpoint.load_weights(model_dir)
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    # The graph owns host weights referenced through serialization.
    graph = build_network(network, weights, request.precision)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(graph.network, config)
    if serialized is None:
        raise RuntimeError("SegGPT TensorRT engine build failed")
    writer.set_header(family="seggpt", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", bytes(serialized))
