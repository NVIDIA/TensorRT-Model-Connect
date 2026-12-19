# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the fixed-profile EfficientLoFTR image pair graph."""

import json
from pathlib import Path

from .onnx_export import HEIGHT, WIDTH, export_graph
from .support import TASK


def load_checkpoint(root):
    from transformers import EfficientLoFTRForKeypointMatching

    model, info = EfficientLoFTRForKeypointMatching.from_pretrained(
        root,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["unexpected_keys"]:
        raise ValueError(f"EfficientLoFTR checkpoint does not match the reference graph: {info}")
    return model.eval()


def build(request, writer):
    if request.task != TASK or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("EfficientLoFTR requires FP32 TensorRT keypoint matching")
    if request.dynamic_kv_cache:
        raise NotImplementedError("efficientloftr does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("efficientloftr does not support max_prefill_tokens")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.image_height not in (None, HEIGHT)
        or request.image_width not in (None, WIDTH)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("EfficientLoFTR requires one unquantized image pair at 480 by 640")
    root = Path(request.model_dir)
    processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    if processor.get("size") != {"height": HEIGHT, "width": WIDTH} or not processor.get(
        "do_grayscale"
    ):
        raise ValueError("EfficientLoFTR requires the pinned grayscale processor profile")

    import tensorrt as trt

    graph = export_graph(load_checkpoint(root))
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph):
        messages = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"EfficientLoFTR ONNX import failed: {messages}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("EfficientLoFTR TensorRT engine build failed")
    writer.set_header(family="efficientloftr", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
