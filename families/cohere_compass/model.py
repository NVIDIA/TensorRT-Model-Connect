# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the self-contained Cohere Compass TensorRT bundle."""

from pathlib import Path

from .checkpoint import Checkpoint, read_object
from .config import _expect, parse_config
from .tokenizer_contract import load_tokenizer


MAX_TOKENS = 2048
MAX_PATCHES = 4096
# BOS, two turn starts, user, assistant, two vision markers and one turn end.
CHAT_FRAME_TOKENS = 8


def _image_profile(raw, cfg):
    expected = {
        "patch_size": cfg.patch_size,
        "temporal_patch_size": cfg.temporal_patch_size,
        "merge_size": cfg.merge_size,
        "do_convert_rgb": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    _expect(raw, expected)
    unit = (cfg.patch_size * cfg.merge_size) ** 2
    size = raw.get("size")
    if not isinstance(size, dict):
        raise ValueError("expected image processor size bounds")
    lo, hi = size.get("shortest_edge"), size.get("longest_edge")
    if type(lo) is not int or type(hi) is not int or not unit <= lo <= hi <= 16777216:
        raise ValueError("invalid image processor pixel bounds")
    limit = min(MAX_PATCHES, hi // cfg.patch_size**2)
    limit -= limit % cfg.merge_size**2
    maximum = limit * cfg.patch_size**2
    if lo > maximum:
        raise ValueError("minimum image size exceeds the TensorRT profile")
    return lo, maximum, limit


def _serialize(writer, name, define, verbose, quant=None):
    import tensorrt as trt

    from .plan_stream import StreamWriter

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    profile = builder.create_optimization_profile()
    graph = define(network, profile)
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(options)
    if options.add_optimization_profile(profile) < 0:
        raise RuntimeError(f"could not add shape profile for {name}")
    with writer.open_section(name) as section:
        if not builder.build_serialized_network_to_stream(
            graph.net, options, StreamWriter(section)
        ):
            raise RuntimeError(f"TensorRT could not build {name}")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("cohere_compass does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cohere_compass does not support max_prefill_tokens")
    if (request.family, request.task, request.backend, request.precision) != (
        "cohere_compass",
        "images_text_to_text",
        "trt",
        "bf16",
    ):
        raise ValueError("Cohere Compass requires images_text_to_text with TensorRT and BF16")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Cohere Compass requires one GPU and batch size one")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError(
            f"cohere_compass supports quantization none or fp8, not {quantization}"
        )
    if (
        request.fp32_layers
        or request.graph_transform is not None
        or any(
            value is not None
            for value in (
                request.mtp_seq_len,
                request.image_height,
                request.image_width,
                request.video_num_frames,
            )
        )
    ):
        raise ValueError("unsupported Cohere Compass build option")
    directory = Path(request.model_dir)
    cfg = parse_config(read_object(directory / "config.json"))
    min_pixels, max_pixels, max_patches = _image_profile(
        read_object(directory / "preprocessor_config.json"), cfg.vision
    )
    pixels_per_image_token = (cfg.vision.patch_size * cfg.vision.merge_size) ** 2
    min_image_tokens = (min_pixels + pixels_per_image_token - 1) // pixels_per_image_token
    minimum = CHAT_FRAME_TOKENS + min_image_tokens + 1
    lengths = min(MAX_TOKENS, cfg.text.max_positions)
    tokens = request.max_sequence_length if request.max_sequence_length is not None else lengths
    if type(tokens) is not int or not minimum <= tokens <= lengths:
        raise ValueError(f"max_sequence_length must be in [{minimum}, {lengths}]")
    generation = read_object(directory / "generation_config.json")
    if generation.get("eos_token_id") != [cfg.text.eos_token_id]:
        raise ValueError("generation_config.json must agree with the model EOS token")
    tokenizer = load_tokenizer(directory / "tokenizer.json", cfg)
    weights = Checkpoint(directory, cfg)
    quant = None
    if quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights, cfg)

    from .decoder import define_decoder
    from .vision import define_vision

    writer.set_header(family="cohere_compass", task=request.task, backend=request.backend)
    _serialize(
        writer,
        "vision.plan",
        lambda net, profile: define_vision(net, profile, cfg.vision, weights, max_patches, quant),
        request.verbose,
        quant,
    )
    deepstack = len(cfg.vision.deepstack_layers)
    _serialize(
        writer,
        "decoder.plan",
        lambda net, profile: define_decoder(
            net, profile, cfg.text, weights, tokens, deepstack, quant
        ),
        request.verbose,
        quant,
    )
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "max_tokens": tokens,
            "max_patches": max_patches,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "text_width": cfg.text.width,
            "text_head_dim": cfg.text.head_dim,
            "rope_axes": cfg.text.rope_axes,
            "rope_theta": cfg.text.rope_theta,
            "sliding_window": cfg.text.sliding_window,
            "full_attention": not all(cfg.text.sliding_layers),
            "sliding_attention": any(cfg.text.sliding_layers),
            "vision_head_dim": cfg.vision.width // cfg.vision.heads,
            "position_side": cfg.vision.position_side,
            "patch_size": cfg.vision.patch_size,
            "temporal_patch_size": cfg.vision.temporal_patch_size,
            "merge_size": cfg.vision.merge_size,
            "deepstack": deepstack,
            "vocab": cfg.text.vocab_size,
            "bos": cfg.text.bos_token_id,
            "eos": cfg.text.eos_token_id,
            "image_id": cfg.image_token_id,
            "video_id": cfg.video_token_id,
            "vision_start_id": cfg.vision_start_token_id,
            "vision_end_id": cfg.vision_end_token_id,
        },
    )
