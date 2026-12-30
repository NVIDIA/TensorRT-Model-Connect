# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Qianfan-OCR vision, language prefill and decode plans as one bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import Checkpoint, QianfanOcrConfig, load_config, validate_tokenizer

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

_TASK = "images_text_to_text"
_DEFAULT_CONTEXT = 8192
_LANGUAGE = "language_model.model"


def _runtime_contract(config: QianfanOcrConfig, precision: str, max_rows: int) -> dict:
    t, v, image = config.text, config.vision, config.image
    return {
        "format": 1,
        "precision": precision,
        "max_sequence_length": max_rows,
        "text": {
            "hidden_size": t.hidden_size,
            "num_layers": t.num_hidden_layers,
            "num_key_value_heads": t.num_key_value_heads,
            "head_dim": t.head_dim,
            "vocab_size": t.vocab_size,
            "rope_theta": t.rope_theta,
        },
        "image": {
            "image_size": v.image_size,
            "patch_size": v.patch_size,
            "tokens_per_tile": v.image_tokens,
            "min_tiles": image.min_tiles,
            "max_tiles": image.max_tiles,
            "mean": list(image.mean),
            "std": list(image.std),
        },
        "image_token_id": config.image_token_id,
        "eos_token_ids": list(config.eos_token_ids),
    }


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Build a single-GPU Qianfan-OCR images-and-text-to-text bundle."""
    if request.task != _TASK or request.backend != "trt":
        raise ValueError(f"qianfan_ocr requires task={_TASK} and backend=trt")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError("qianfan_ocr supports BF16 and FP32")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("qianfan_ocr requires batch size and parallel sizes of 1")
    if request.fp32_layers:
        raise ValueError("qianfan_ocr does not support FP32 layer overrides")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError("qianfan_ocr quantization must be none or fp8")
    if quantization != "none" and request.precision != "bf16":
        raise ValueError("qianfan_ocr FP8 quantization requires precision bf16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("qianfan_ocr does not support dynamic_kv_cache")
    if any(value is not None for value in (request.image_height, request.image_width,
                                           request.video_num_frames, request.mtp_seq_len)):
        raise ValueError("qianfan_ocr derives image sizes from its processor and has no video or MTP input")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("qianfan_ocr does not support max_prefill_tokens")

    directory = Path(request.model_dir)
    config = load_config(directory)
    row_bytes = config.text.num_key_value_heads * config.text.head_dim * (2 if request.precision == "bf16" else 4)
    if row_bytes % 256:
        raise ValueError("qianfan_ocr decode requires a 256-byte aligned KV row")
    tokenizer_bytes, tokenizer = validate_tokenizer(directory / "tokenizer.json", config)
    max_rows = request.max_sequence_length
    if max_rows is None:
        max_rows = min(_DEFAULT_CONTEXT, config.text.max_position_embeddings)
    if not 2 <= max_rows <= config.text.max_position_embeddings:
        raise ValueError("max_sequence_length must be in the checkpoint's context range")
    tile_count = config.image.min_tiles + (config.image.min_tiles > 1)
    # An explicit empty system turn replaces the default system text.
    minimum_prompt = (
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\n<img>" + "<IMG_CONTEXT>" * (tile_count * config.vision.image_tokens)
        + "</img>\n<|im_end|>\n<|im_start|>assistant\n"
    )
    if max_rows < len(tokenizer.encode(minimum_prompt, add_special_tokens=False).ids):
        raise ValueError("max_sequence_length cannot fit the smallest image prompt")

    from .decoder_engine import build_decoder_engines
    from .vision_engine import build_vision_engine

    with Checkpoint() as checkpoint:
        checkpoint.open(directory)
        checkpoint.validate(config)
        table = checkpoint.raw("language_model.model.embed_tokens.weight")
        writer.set_header(family="qianfan_ocr", task=request.task, backend=request.backend)
        writer.add_json("runtime.json", _runtime_contract(config, request.precision, max_rows))
        writer.add_bytes("vision.plan", build_vision_engine(checkpoint, config, request.precision,
                                                             verbose=request.verbose))
        quant = None
        if quantization != "none":
            from .quantization import decoder_quantization

            norm = checkpoint.get(f"{_LANGUAGE}.norm.weight")
            quant = decoder_quantization(config.text, norm, quantization)
        prefill, decode = build_decoder_engines(checkpoint, config, request.precision, max_rows,
                                                verbose=request.verbose, quant=quant)
        writer.add_bytes("prefill.plan", prefill)
        writer.add_bytes("decode.plan", decode)
        with writer.open_section("token_embedding.bf16") as section:
            import torch

            section.write(memoryview(table.contiguous().view(torch.uint8).numpy()))
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
