# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package the T5Gemma encoder and incremental decoder as a native bundle."""

from .config import parse_config, parse_json_object
from .quantization import (
    FORMATS,
    gemm_input_scales,
    load_activation_scales,
    reject_quantized_checkpoint,
)
from .tokenizer import checked_tokenizer_bytes
from .weights import open_weights


def build(request, writer):
    if request.task != "conditional_text_generation" or request.backend != "trt":
        raise ValueError("T5Gemma requires conditional_text_generation and the trt backend")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError("T5Gemma supports bf16 and fp32")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"t5gemma quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and request.precision != "bf16":
        raise ValueError(f"t5gemma quantization={quantization} requires precision bf16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("t5gemma does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("T5Gemma requires batch-one, single-GPU text execution")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("t5gemma does not support max_prefill_tokens")

    directory = request.model_dir
    raw = parse_json_object((directory / "config.json").read_bytes())
    generation_path = directory / "generation_config.json"
    generation = (
        parse_json_object(generation_path.read_bytes()) if generation_path.is_file() else {}
    )
    slots = 128 if request.max_sequence_length is None else request.max_sequence_length
    cfg = parse_config(raw, generation, slots)
    tokenizer = checked_tokenizer_bytes(directory / "tokenizer.json", cfg.decoder.vocab)
    reject_quantized_checkpoint(directory)
    fp8_scales = None
    if quantization is not None:
        fp8_scales = gemm_input_scales(cfg, load_activation_scales(cfg))

    from .engines import write_engine

    writer.set_header(family="t5gemma", task=request.task, backend=request.backend)
    with open_weights(directory, cfg, framework="pt") as weights:
        for section, encoder in (("encoder.plan", True), ("engine.plan", False)):
            write_engine(
                writer,
                section,
                cfg,
                weights,
                verbose=request.verbose,
                encoder=encoder,
                precision=request.precision,
                fp8_scales=fp8_scales,
            )
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": cfg.sequence_length,
            "kv_width": cfg.decoder.kv_width,
            "decoder_layers": len(cfg.decoder.layers),
            "vocab_size": cfg.decoder.vocab,
            "decoder_start_token_id": cfg.decoder_start,
            "eos_token_ids": cfg.eos,
            "pad_token_id": cfg.pad,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
