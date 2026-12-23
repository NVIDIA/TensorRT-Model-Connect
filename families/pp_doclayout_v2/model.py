# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build PP-DocLayoutV2 detection (fp16 by default) and reading-order engines."""

from functools import partial
from pathlib import Path

from .config import INPUT_SIZE, QUERIES, load_config, validate_config


def _detector(network, weights, precision="fp16"):
    import tensorrt as trt

    from . import backbone_builder, decoder_builder, encoder_builder
    from . import graph as g

    settings = {
        "num_queries": QUERIES,
        "d_model": 256,
        "encode_proj_layers": (2,),
        "encoder_hidden_dim": 256,
        "encoder_attention_heads": 8,
        "positional_encoding_temperature": 10000,
        "bottlenecks": 3,
        "decoder_layers": 6,
        "decoder_attention_heads": 8,
        "decoder_n_points": 4,
        "offset_scale": 0.5,
    }
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, INPUT_SIZE, INPUT_SIZE))
    # In fp16 the backbone and the encoder convolutions run in fp16; the encoder
    # transformer layer and the whole decoder (query selection, deformable
    # attention, box refinement) stay FP32, so the outputs are FP32 in both.
    hidden = g.cast(network, pixels, trt.float16 if precision == "fp16" else trt.float32)
    levels = backbone_builder.build_backbone(network, hidden, weights)[1:]
    dtype = g.numpy_type(hidden)
    fused = encoder_builder.build_encoder(network, levels, weights, settings, dtype)
    projected = encoder_builder.project_for_decoder(network, fused, weights, dtype)
    shapes = [(int(level.shape[2]), int(level.shape[3])) for level in projected]
    memory = g.concat(network, [g.spatial_to_tokens(network, level) for level in projected], 1)
    memory = g.cast(network, memory, trt.float32)
    return zip(
        ("logits", "boxes"),
        decoder_builder.build_decoder(network, memory, shapes, weights, settings),
        strict=True,
    )


def _serialize(graph, weights, verbose):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    for name, tensor in graph(network, weights):
        tensor.name = name
        network.mark_output(tensor)
    config = builder.create_builder_config()
    config.builder_optimization_level = 2
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        name = getattr(graph, "func", graph).__name__
        raise RuntimeError(f"PP-DocLayoutV2 {name} engine build failed")
    return bytes(serialized)


def build(request, writer):
    if request.task not in ("document_layout", "image_to_boxes") or request.backend != "trt":
        raise ValueError(
            "pp_doclayout_v2 supports document_layout and image_to_boxes with backend=trt"
        )
    precision = request.precision.lower()
    if precision not in ("fp16", "fp32"):
        raise ValueError("pp_doclayout_v2 supports precision=fp16 and precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_doclayout_v2 does not support dynamic_kv_cache")
    if request.graph_transform is not None:
        raise ValueError("pp_doclayout_v2 does not support graph_transform")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("pp_doclayout_v2 supports only single-image unquantized inference")
    if request.image_height not in (None, INPUT_SIZE) or request.image_width not in (
        None,
        INPUT_SIZE,
    ):
        raise ValueError("pp_doclayout_v2 requires an 800x800 network input")

    model_dir = Path(request.model_dir)
    runtime = validate_config(
        load_config(model_dir / "config.json"),
        load_config(model_dir / "preprocessor_config.json"),
    )
    from .order_builder import build_order
    from .weights import load_weights

    weights = load_weights(model_dir / "model.safetensors")
    detector = _serialize(partial(_detector, precision=precision), weights, request.verbose)
    order = _serialize(build_order, weights, request.verbose)
    writer.set_header(family="pp_doclayout_v2", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime)
    writer.add_bytes("detector.plan", detector)
    writer.add_bytes("order.plan", order)
