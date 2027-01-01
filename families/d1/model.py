# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d1 bundle: the vision crop engine, the full-prompt decoder engine and the runtime data."""

from pathlib import Path

import tensorrt as trt

from .contract import WEIGHTS, backbone_profile, checkpoint_settings, runtime_config, vision_profile


def _build(network_builder, profile_shapes, verbose, configure=None):
    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    _graph = network_builder(network)  # keeps the constant storage alive through the build
    profile = builder.create_optimization_profile()
    for name, shapes in profile_shapes.items():
        profile.set_shape(name, *shapes)
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.add_optimization_profile(profile)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    settings.clear_flag(trt.BuilderFlag.TF32)
    if configure is not None:
        configure(settings)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("TensorRT could not build the d1 engine")
    return bytes(plan)


def build(request, writer):
    from safetensors.torch import load_file
    import torch

    from .backbone import backbone_network
    from .cli import normalize_build_request
    from .vision import vision_network

    request = normalize_build_request(request)
    root = Path(request.model_dir)
    text, vision, image, _, image_token = checkpoint_settings(root)
    if request.max_sequence_length > text["max_position_embeddings"]:
        raise ValueError("max_sequence_length exceeds the checkpoint's context length")
    fp8 = None
    if request.quantization == "fp8":
        from .quantization import FP8Projections, calibrate, projection_names

        fp8 = FP8Projections(calibrate(root, projection_names(text)))
    weights = load_file(root / WEIGHTS)
    writer.set_header(family="d1", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime_config(text, vision, image, image_token, request.max_sequence_length))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    for section, name in (("embedding.bin", "model.language_model.embed_tokens.weight"),
                          ("positions.bin", "model.vision_tower.vision_model.embeddings.position_embedding.weight")):
        with writer.open_section(section) as out:
            out.write(weights[name].contiguous().view(torch.int16).numpy().tobytes())
    writer.add_bytes("vision.plan", _build(lambda network: vision_network(network, weights, vision),
                                           vision_profile(image["max_patches"], vision["hidden_size"]),
                                           request.verbose))
    width = text["hidden_size"]
    configure = None
    if fp8 is not None:
        from .quantization import configure_build as configure
    writer.add_bytes("backbone.plan", _build(lambda network: backbone_network(network, weights, text, fp8),
                                             backbone_profile(request.max_sequence_length, width,
                                                              width // text["num_attention_heads"]),
                                             request.verbose, configure))
