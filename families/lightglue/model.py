# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from pathlib import Path

from .config import LAYERS, MAX_CANDIDATES, read_config
from .weights import read_weights


def build(request, writer):
    if request.task != "images_to_keypoint_matches" or request.backend != "trt":
        raise ValueError("LightGlue requires images_to_keypoint_matches and backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lightglue does not support dynamic_kv_cache")
    if (
        request.precision != "fp32"
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("LightGlue requires a single FP32 image pair at the processor profile")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lightglue does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    config = read_config(directory)
    if request.image_height not in (None, config.height) or request.image_width not in (
        None,
        config.width,
    ):
        raise ValueError("LightGlue requires the checkpoint's image processor dimensions")
    weights = read_weights(directory)

    import tensorrt as trt

    from .graph import assignment, detector, matching_layer

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    writer.set_header(family="lightglue", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", asdict(config))
    writer.add_bytes(
        "detector.plan", _plan(trt, builder, weights, lambda graph: detector(graph, config))
    )
    for index in range(LAYERS):
        plan = _plan(
            trt, builder, weights, lambda graph: matching_layer(graph, index), dynamic=True
        )
        writer.add_bytes(f"matching_{index}.plan", plan)
    writer.add_bytes("assignment.plan", _plan(trt, builder, weights, assignment, dynamic=True))


def _plan(trt, builder, weights, populate, *, dynamic=False):
    from .graph import Graph

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    graph = Graph(network, weights)
    populate(graph)
    if dynamic:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            tensor = network.get_input(i)
            width = tensor.shape[1]
            profile.set_shape(tensor.name, (1, width), (512, width), (MAX_CANDIDATES, width))
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not add the LightGlue optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not build a LightGlue network")
    return bytes(plan)
