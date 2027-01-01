# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Music Flamingo encoder, decoder and host-side assets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import Checkpoint, engine_array
from .cli import BuildRequest, coerce_request
from .config import (
    CHUNK_SECONDS,
    DEFAULT_MAX_SEQUENCE_LENGTH,
    HOP_LENGTH,
    N_FFT,
    PREFILL_MAX_ROWS,
    SAMPLE_RATE,
    MusicFlamingoConfig,
    expected_tensors,
    load_json,
    parse_config,
    validate_preprocessor,
)
from .tokenizer import tokenizer_assets

if TYPE_CHECKING:
    from tensorrt_model_connect.bundle_writer import BundleWriter

_EMBEDDING_ROWS_PER_WRITE = 8192


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"musicflamingo checkpoint file is missing: {path.name}")
    return load_json(path.read_text(encoding="utf-8"), path.name)


def _mel_filters(preprocessor: dict) -> np.ndarray:
    """The checkpoint feature extractor's own filter bank, as float32 ``[freq_bins, mels]``."""
    from transformers import WhisperFeatureExtractor

    extractor = WhisperFeatureExtractor.from_dict(preprocessor["feature_extractor"])
    filters = np.asarray(extractor.mel_filters, dtype=np.float32)
    if filters.shape != (N_FFT // 2 + 1, extractor.feature_size):
        raise ValueError(f"unexpected mel filter bank shape {filters.shape}")
    return filters


def default_system_message(template: str) -> str:
    """Extract the checkpoint's static default message without executing its template."""
    prefix = "{% if messages[0]['role'] != 'system' %}<|im_start|>system\n"
    end = "<|im_end|>\n{% endif %}"
    message, found, _ = template.removeprefix(prefix).partition(end)
    if (
        not template.startswith(prefix) or not found
        or not 1 <= len(message.encode("utf-8")) <= 4096
        or any(marker in message for marker in "<>{}")
    ):
        raise ValueError("Music Flamingo chat template is missing its static default system message")
    return message


def _write_embeddings(writer: "BundleWriter", weights: Checkpoint, config: MusicFlamingoConfig,
                      precision: str) -> None:
    table = weights.matrix("language_model.model.embed_tokens.weight",
                           (config.text.vocab_size, config.text.hidden_size))
    with writer.open_section("embed_tokens.bin") as output:
        for start in range(0, table.shape[0], _EMBEDDING_ROWS_PER_WRITE):
            rows = table[start : start + _EMBEDDING_ROWS_PER_WRITE]
            output.write(engine_array(rows, precision).tobytes())


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build a Music Flamingo instruction-generation bundle."""
    request = coerce_request(request)
    model_dir = Path(request.model_dir)
    config = parse_config(_read_json(model_dir / "config.json"))
    capacity = DEFAULT_MAX_SEQUENCE_LENGTH if request.max_sequence_length is None else request.max_sequence_length
    if type(capacity) is not int or not 1 <= capacity <= config.text.max_position_embeddings:
        raise ValueError(f"max_sequence_length must be an integer in [1, {config.text.max_position_embeddings}]")
    prefill_rows = min(PREFILL_MAX_ROWS, capacity)
    preprocessor = _read_json(model_dir / "processor_config.json")
    validate_preprocessor(preprocessor, config)
    system_message = default_system_message((model_dir / "chat_template.jinja").read_text(encoding="utf-8"))
    filters = _mel_filters(preprocessor)
    tokenizer, stops = tokenizer_assets(model_dir, config)

    from .graph import build_decoder, build_encoder

    weights = Checkpoint(model_dir)
    weights.validate(expected_tensors(config))
    precision = request.precision
    quant = None
    if request.quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(model_dir, config.text.num_hidden_layers, request.quantization)
    writer.set_header(family="musicflamingo", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", build_encoder(config, weights, precision,
                                                   verbose=request.verbose))
    writer.add_bytes("decoder.plan", build_decoder(config, weights, precision, capacity,
                                                   prefill_rows, verbose=request.verbose, quant=quant))
    _write_embeddings(writer, weights, config, precision)
    leftover = weights.unconsumed()
    if leftover:
        raise ValueError(f"musicflamingo did not consume checkpoint tensors: {leftover[:8]}")
    writer.add_bytes("mel_filters.f32", filters.tobytes())
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {
        "version": 1,
        "precision": precision,
        "sample_rate": SAMPLE_RATE,
        "chunk_samples": SAMPLE_RATE * CHUNK_SECONDS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "num_mel_bins": config.audio.num_mel_bins,
        "mel_frames_per_chunk": config.mel_frames_per_chunk,
        "audio_tokens_per_chunk": config.audio_tokens_per_chunk,
        "hidden_size": config.text.hidden_size,
        "vocab_size": config.text.vocab_size,
        "num_hidden_layers": config.text.num_hidden_layers,
        "kv_width": config.text.num_key_value_heads * config.text.head_dim,
        "max_cache_length": capacity,
        "prefill_max_rows": prefill_rows,
        "audio_token_id": config.audio_token_id,
        "audio_bos_token_id": config.audio_bos_token_id,
        "audio_eos_token_id": config.audio_eos_token_id,
        "system_message": system_message,
        "eos_token_ids": stops,
    })
