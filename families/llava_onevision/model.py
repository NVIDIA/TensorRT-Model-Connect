# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build family-owned TensorRT engines and the host embedding tables."""

from pathlib import Path

from .checkpoint import TEXT, CheckpointWeights, expected_shapes
from .config import ModelConfig, read_json
from .tokenizer_config import validate_tokenizer

TASKS = ("images_text_to_text", "video_text_to_text")
VISION_BATCH = 4
DEFAULT_CONTEXT = 8192
PREFILL_CHUNK = 128


def _check_preprocessor(document, model, *, video=False):
    expected = {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_pad": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "resample": 3,
        "rescale_factor": 1 / 255,
        "size": {"height": model.vision.image_size, "width": model.vision.image_size},
    }
    if video:
        expected.update(do_sample_frames=False, do_center_crop=None, crop_size=None)
    else:
        expected["image_grid_pinpoints"] = [list(point) for point in model.grid_pinpoints]
    for name, expected_value in expected.items():
        value = document.get(name)
        if type(value) is not type(expected_value) or value != expected_value:
            raise ValueError(f"LLaVA-OneVision preprocessor field {name} does not match the graph")


def build(request, writer):
    """Compile the exact OneVision feature path and the Qwen2 generation path."""
    if request.backend != "trt" or request.task not in TASKS:
        raise ValueError("LLaVA-OneVision requires an image/video text task and the TensorRT backend")
    if request.precision.lower() != "fp16":
        raise ValueError("LLaVA-OneVision supports fp16 weights only")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"llava_onevision supports quantization fp8 or none; got {request.quantization!r}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("llava_onevision does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("llava_onevision does not support max_prefill_tokens")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"LLaVA-OneVision does not expose {name}")
    root = Path(request.model_dir)
    model = ModelConfig.from_dir(root)
    _check_preprocessor(read_json(root / "preprocessor_config.json"), model)
    _check_preprocessor(read_json(root / "video_preprocessor_config.json"), model, video=True)
    text = model.text
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(text.max_position_embeddings, DEFAULT_CONTEXT)
    if type(capacity) is not int or not 1 <= capacity <= text.max_position_embeddings:
        raise ValueError("LLaVA-OneVision context exceeds the checkpoint limits")
    chunk = min(capacity, PREFILL_CHUNK)
    tokenizer = (root / "tokenizer.json").read_bytes()
    validate_tokenizer(tokenizer, model)

    from .graph import build_decoder, build_vision

    with CheckpointWeights(root, expected_shapes(model)) as weights:
        quant = None
        if request.quantization == "fp8":
            from .quantization import make_quant_context

            quant = make_quant_context(expected_shapes(model), model, "fp8")
        writer.set_header(family="llava_onevision", task=request.task, backend=request.backend)
        writer.add_bytes("vision.plan", build_vision(
            model, weights, max_tiles=VISION_BATCH, verbose=request.verbose))
        writer.add_bytes("decoder.plan", build_decoder(
            model, weights, capacity, chunk, verbose=request.verbose, quant=quant))
        with writer.open_section("embeddings.f16") as section:
            section.write(weights[f"{TEXT}.embed_tokens.weight"].astype("<f2", copy=False).tobytes())
        writer.add_bytes("newline.f32", weights["image_newline"].astype("<f4").tobytes())
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {
        "format": 1,
        "max_sequence_length": capacity,
        "max_prefill_chunk": chunk,
        "vision_batch": VISION_BATCH,
        "hidden_size": text.hidden_size,
        "num_hidden_layers": text.num_hidden_layers,
        "num_key_value_heads": text.num_key_value_heads,
        "head_dim": text.head_dim,
        "vocab_size": text.vocab_size,
        "rope_theta": text.rope_theta,
        "image_token_id": model.image_token_id,
        "video_token_id": model.video_token_id,
        "eos_token_id": model.eos_token_id,
        "image_size": model.vision.image_size,
        "patch_side": model.vision.patches_per_side,
        "image_grid_pinpoints": model.grid_pinpoints,
    })
