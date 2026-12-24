# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the tiled vision tower, tokenizer, and reference-window decoder."""

import gc
import json
from pathlib import Path

from safetensors import safe_open


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("images_text_to_text", "trt", "fp32"):
        raise ValueError("Unlimited-OCR requires the FP32 TensorRT images_text_to_text task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("unlimited_ocr does not support dynamic_kv_cache")
    if (request.max_batch_size != 1 or request.tensor_parallel_size != 1
            or request.context_parallel_size != 1
            or request.quantization not in (None, "none", "fp8") or request.fp32_layers
            or request.image_height or request.image_width or request.video_num_frames
            or request.mtp_seq_len):
        raise ValueError(
            "Unlimited-OCR requires single-request fixed-capacity inference, "
            "unquantized or quantization=fp8"
        )
    fp8 = request.quantization == "fp8"

    import ml_dtypes  # noqa: F401  # Register BF16 storage with NumPy.
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from .decoder import write_plan
    from .vision import write_plans

    path = Path(request.model_dir)
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"Unlimited-OCR requires {index_path.name}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if len(shards) != 1 or any(Path(shard).name != shard for shard in shards):
        raise ValueError("Unlimited-OCR requires its original single safetensors shard")
    checkpoint, loading = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True,
    )
    if fp8 and (getattr(checkpoint.config, "quantization_config", None)
                or (path / "hf_quant_config.json").is_file()):
        raise ValueError("Unlimited-OCR fp8 quantizes the original bf16 checkpoint itself")
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Unlimited-OCR checkpoint is incomplete: {loading}")
    config = checkpoint.config.text_config
    generation = checkpoint.generation_config
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    image = processor.image_processor
    if (image.tile_size != 640 or image.size != {"height": 1024, "width": 1024}
            or not image.crop_to_patches or image.min_patches != 2 or image.max_patches != 32
            or not image.do_normalize or not image.do_rescale
            or list(image.background_color) != [127, 127, 127]
            or list(image.image_mean) != [0.5, 0.5, 0.5] or list(image.image_std) != [0.5, 0.5, 0.5]
            or float(image.rescale_factor) != 1 / 255
            or config.num_attention_heads != config.num_key_value_heads
            or config.layer_types != ["reference_sliding_attention"] * config.num_hidden_layers
            or config.rope_parameters["rope_type"] != "default"
            or config.topk_method != "greedy" or config.hidden_act != "silu"
            or config.attention_bias or config.mlp_bias):
        raise ValueError("unsupported Unlimited-OCR checkpoint topology or image preprocessing")
    max_length = request.max_sequence_length or 4096
    if not 275 <= max_length <= config.max_position_embeddings:
        raise ValueError("Unlimited-OCR sequence length must leave room for at least one generated token")
    metadata = {
        "capacity": max_length,
        "width": config.hidden_size,
        "vocab": config.vocab_size,
        "layers": config.num_hidden_layers,
        "cache_width": config.num_key_value_heads * config.head_dim,
        "sliding_window": config.sliding_window,
        "bos": generation.bos_token_id,
        "eos": generation.eos_token_id,
        "image_token": processor.image_token_id,
        "ngram_size": generation.no_repeat_ngram_size,
        "ngram_window": getattr(generation, "no_repeat_ngram_window_size", 128),
    }
    # The pinned bundle expects the stock one-image prompt: BOS, image rows, user text.
    check = processor.tokenizer("<image>document parsing.").input_ids
    if check[:2] != [metadata["bos"], metadata["image_token"]]:
        raise ValueError("Unlimited-OCR tokenizer disagrees with its image-prompt format")

    writer.set_header(family="unlimited_ocr", task=request.task, backend=request.backend)
    write_plans(checkpoint.model, writer, request.verbose)
    del checkpoint
    gc.collect()
    with safe_open(path / next(iter(shards)), framework="np") as weights:
        with writer.open_section("decoder.plan") as output:
            write_plan(output, weights, config, max_length, request.verbose, fp8=fp8)
        for name, key in (
            ("embedding.bin", "model.embed_tokens.weight"),
            ("newline.bin", "model.image_newline"),
            ("separator.bin", "model.view_seperator"),
        ):
            writer.add_bytes(name, weights.get_tensor(key).astype("<f4").tobytes())
    writer.add_json("runtime.json", metadata)
    writer.add_bytes("tokenizer.json", (path / "tokenizer.json").read_bytes())
