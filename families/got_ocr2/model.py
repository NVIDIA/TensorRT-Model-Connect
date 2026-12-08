# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public build entry point for the single-image GOT-OCR 2.0 family."""

from pathlib import Path

from .config import (IMAGE_TOKENS, MAX_CAPACITY, TEXT, generation_config, model_config,
                     processor_config, read_config, tokenizer_config)

PROMPT_PREFIX = (
    "<|im_start|>system\nYou should follow the instructions carefully and explain your answers in detail."
    "<|im_end|><|im_start|>user\n<img>"
)
PROMPT_SUFFIX = "</img>\n OCR: <|im_end|><|im_start|>assistant\n"
IMAGE_PLACEHOLDER = "<imgpad>"


def prompt_tokens(tokenizer_path, image_id):
    """Tokenize the complete prompt before splitting at its image positions."""
    from tokenizers import Tokenizer

    tokenizer_config(read_config(tokenizer_path), TEXT["vocab_size"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = tokenizer.encode(PROMPT_PREFIX + IMAGE_PLACEHOLDER * IMAGE_TOKENS + PROMPT_SUFFIX,
                           add_special_tokens=False).ids
    start = ids.index(image_id) if image_id in ids else 0
    if (not start or start + IMAGE_TOKENS >= len(ids)
            or ids.count(image_id) != IMAGE_TOKENS
            or ids[start:start + IMAGE_TOKENS] != [image_id] * IMAGE_TOKENS
            or any(not 0 <= token < TEXT["vocab_size"] for token in ids)):
        raise ValueError("GOT-OCR 2.0 tokenizer cannot frame the image prompt")
    stop = [tokenizer.token_to_id(token) for token in ("<|endoftext|>", "<|im_end|>")]
    if tokenizer.get_vocab_size() != TEXT["vocab_size"] or stop != [151643, 151645]:
        raise ValueError("GOT-OCR 2.0 tokenizer does not match the vocabulary or stop tokens")
    return ids[:start], ids[start + IMAGE_TOKENS:], stop


def runtime_config(directory, capacity):
    """Resolve the native bundle contract before creating any engine."""
    model = model_config(read_config(directory / "config.json"))
    image = processor_config(read_config(directory / "preprocessor_config.json"))
    generation_config(read_config(directory / "generation_config.json"))
    prefix, suffix, stop = prompt_tokens(directory / "tokenizer.json", model["image_token_id"])
    length = len(prefix) + IMAGE_TOKENS + len(suffix)
    if type(capacity) is not int or not length < capacity <= MAX_CAPACITY:
        raise ValueError("GOT-OCR 2.0 capacity must fit the prompt and at least one output token")
    return {
        "format_version": 1, "precision": "fp32", "max_sequence_length": capacity,
        "max_new_tokens": min(1024, capacity - length), "image_token_id": model["image_token_id"],
        "eos_token_ids": stop, "prompt_prefix_ids": prefix, "prompt_suffix_ids": suffix,
        "image_processor": image,
    }


def build(request, writer):
    """Build and package both native TensorRT engines from original weights."""
    if (request.family, request.task, request.backend, request.precision) != (
        "got_ocr2", "images_text_to_text", "trt", "fp32",
    ):
        raise ValueError("GOT-OCR 2.0 builds images_text_to_text with the TensorRT FP32 backend")
    if any(type(n) is not int or n != 1
           for n in (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size)):
        raise ValueError("GOT-OCR 2.0 supports batch 1, TP1, and CP1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("got_ocr2 does not support dynamic_kv_cache")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("GOT-OCR 2.0 uses unquantized FP32 with a request-owned K/V cache")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames,
                                           request.mtp_seq_len, request.graph_transform)):
        raise ValueError("GOT-OCR 2.0 uses a fixed image profile")
    if request.max_prefill_tokens is not None:
        raise NotImplementedError("got_ocr2 does not support max_prefill_tokens")

    from .checkpoint import EMBEDDING, LANGUAGE, PROJECTOR, VISION_TOWER, load_weights, validate_checkpoint
    from .graph import build_decoder_engine
    from .vision import build_vision_engine

    directory = Path(request.model_dir)
    capacity = MAX_CAPACITY if request.max_sequence_length is None else request.max_sequence_length
    runtime = runtime_config(directory, capacity)
    checkpoint = directory / "model.safetensors"
    validate_checkpoint(checkpoint)
    length = len(runtime["prompt_prefix_ids"]) + IMAGE_TOKENS + len(runtime["prompt_suffix_ids"])

    writer.set_header(family="got_ocr2", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime)
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    vision = load_weights(checkpoint, (VISION_TOWER, PROJECTOR))
    writer.add_bytes("vision.plan", build_vision_engine(vision, verbose=request.verbose))
    del vision
    decoder = load_weights(checkpoint, (LANGUAGE,))
    writer.add_bytes("embedding.bin", decoder[EMBEDDING].tobytes())
    writer.add_bytes("decoder.plan", build_decoder_engine(decoder, capacity, length, verbose=request.verbose))
