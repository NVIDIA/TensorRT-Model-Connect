# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the official TVP visual prompt, backbone and grounding head."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .onnx_export import FRAMES, IMAGE_SIZE, TEXT_LENGTH, export
from .support import TASK

def _build_engine(graph, verbose):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(graph)):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"TVP ONNX import failed: {errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TVP TensorRT build returned no engine")
    return bytes(plan)


def _preprocessor(root):
    from transformers import TvpImageProcessor

    raw = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    processor = TvpImageProcessor.from_dict(raw)
    if (
        not all((processor.do_resize, processor.do_pad, processor.do_normalize,
                 processor.do_flip_channel_order))
        or processor.do_center_crop
        or processor.do_rescale
        or processor.size.longest_edge != IMAGE_SIZE
        or (processor.pad_size.height, processor.pad_size.width) != (IMAGE_SIZE, IMAGE_SIZE)
        or processor.resample != 2
        or processor.pad_mode != "constant"
        or processor.constant_values != 0
    ):
        raise ValueError("Unsupported TVP checkpoint image preprocessing")
    return {"mean": processor.image_mean, "std": processor.image_std}


def build(request, writer):
    if request.task != TASK or request.precision != "fp32" or request.backend != "trt":
        raise ValueError("TVP supports FP32 TensorRT temporal grounding")
    if request.dynamic_kv_cache:
        raise NotImplementedError("tvp does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("tvp does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.max_sequence_length not in (None, TEXT_LENGTH)
        or request.image_height not in (None, IMAGE_SIZE)
        or request.image_width not in (None, IMAGE_SIZE)
        or request.video_num_frames not in (None, FRAMES)
        or request.mtp_seq_len is not None
    ):
        raise ValueError("TVP requires one clip of 48 frames and 100 text positions")
    root = Path(request.model_dir)
    preprocessing = _preprocessor(root)
    with TemporaryDirectory(prefix="trtmc-tvp-") as temporary:
        graph = Path(temporary) / "tvp.onnx"
        export(root, graph)
        plan = _build_engine(graph, request.verbose)
    writer.set_header(family="tvp", task=request.task, backend=request.backend)
    writer.add_json("preprocessor.json", preprocessing)
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_bytes("engine.plan", plan)
