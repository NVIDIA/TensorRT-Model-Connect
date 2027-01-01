# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audio Flamingo 3 (``AudioFlamingo3ForConditionalGeneration``) bundle builder for ``audio_text_to_text``.

The bundle holds an audio engine (one 30 s window of log-mel features to projected audio embeddings), a Qwen2
decoder engine with a prefill-chunk and a one-row profile, the Slaney mel filter bank of the checkpoint's
WhisperFeatureExtractor, the checkpoint tokenizer and ``runtime.json``. The native runtime splits the audio into
windows, computes the log-mel features, expands the audio placeholder and renders the chat template as the
checkpoint's AudioFlamingo3Processor does.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checkpoint import Checkpoint, load_config
from .checkpoint_contract import (
    AUDIO_TOKEN,
    audio_settings,
    chat_template,
    require_tokenizer_config,
    tokenizer_bytes,
)
from .decoder import PREFILL_CHUNK, build_decoder_engine
from .encoder import build_audio_engine
from .quantization import QUANTIZATIONS, decoder_quantization

FAMILY = "audioflamingo3"
TASK = "audio_text_to_text"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def _mel_filters(audio: dict) -> np.ndarray:
    """The WhisperFeatureExtractor bank: [n_fft / 2 + 1, mel bins], Slaney scale and norm, 0 Hz .. Nyquist."""
    from transformers.audio_utils import mel_filter_bank

    filters = mel_filter_bank(
        num_frequency_bins=1 + audio["n_fft"] // 2,
        num_mel_filters=audio["num_mel_bins"],
        min_frequency=0.0,
        max_frequency=audio["sampling_rate"] / 2.0,
        sampling_rate=audio["sampling_rate"],
        norm="slaney",
        mel_scale="slaney",
    )
    return np.ascontiguousarray(filters, dtype=np.float32)


def _default_capacity(model_dir: Path, max_positions: int) -> int:
    """The tokenizer's model_max_length (prompt plus generated tokens), within the decoder's positions."""
    tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    capacity = tokenizer_config.get("model_max_length", max_positions)
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(f"{FAMILY} tokenizer model_max_length must be a positive integer")
    return min(capacity, max_positions)


def build(request, writer) -> None:
    """Build one Audio Flamingo 3 bundle; every shared request option is consumed or rejected."""
    if request.task != TASK:
        raise ValueError(f"{FAMILY} supports only the {TASK} task")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only the trt backend")
    precision = str(request.precision).lower()
    if precision not in {"bf16", "fp32"}:
        raise ValueError(f"{FAMILY} precision must be bf16 (the checkpoint's) or fp32")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError(f"{FAMILY} runs on one GPU without tensor or context parallelism")
    if request.max_batch_size != 1:
        raise ValueError(f"{FAMILY} supports max_batch_size 1 only")
    quantization = "none" if request.quantization is None else str(request.quantization).lower()
    if quantization not in ("none", *QUANTIZATIONS):
        raise ValueError(f"{FAMILY} quantization must be none or fp8")
    if quantization != "none" and precision != "bf16":
        raise ValueError(f"{FAMILY} FP8 quantizes the BF16 decoder; use precision bf16")
    if request.fp32_layers:
        raise ValueError(f"{FAMILY} does not support fp32_layers")
    if request.dynamic_kv_cache:
        raise NotImplementedError("audioflamingo3 does not support dynamic_kv_cache")
    if request.image_height is not None or request.image_width is not None:
        raise ValueError(f"{FAMILY} has no image input; image_height/width are not used")
    if request.video_num_frames is not None:
        raise ValueError(f"{FAMILY} does not support video input")
    if request.mtp_seq_len is not None:
        raise ValueError(f"{FAMILY} has no multi-token prediction head")
    if request.graph_transform is not None:
        raise ValueError(f"{FAMILY} does not support graph transforms")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    tokenizer = tokenizer_bytes(model_dir, vocab_size=config.text.vocab_size)
    require_tokenizer_config(model_dir)
    chat_template(model_dir)
    audio = audio_settings(model_dir)
    if audio["num_mel_bins"] != config.audio.num_mel_bins or \
            audio["window_frames"] != 2 * config.audio.max_source_positions:
        raise ValueError(f"{FAMILY}: the feature extractor and the audio encoder disagree on the window geometry")
    text = config.text
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = _default_capacity(model_dir, text.max_position_embeddings)
    if type(capacity) is not int or not 1 < capacity <= text.max_position_embeddings:
        raise ValueError(f"{FAMILY} max_sequence_length must be in (1, {text.max_position_embeddings}]")
    checkpoint = Checkpoint(model_dir)
    verbose = bool(request.verbose)
    # Calibrate before the engines are built, so the Transformers model and the builder do not share the GPU.
    quant = None if quantization == "none" else decoder_quantization(model_dir, text.num_layers, quantization)

    writer.set_header(family="audioflamingo3", task=request.task, backend=request.backend)
    writer.add_bytes("audio.plan", build_audio_engine(checkpoint, config, precision, verbose))
    writer.add_bytes("decoder.plan", build_decoder_engine(checkpoint, config, precision, capacity, verbose,
                                                           quant))
    writer.add_bytes("mel_filters.bin", _mel_filters(audio).tobytes())
    writer.add_json("runtime.json", {
        "schema_version": 1,
        "precision": precision,
        "hidden_size": text.hidden_size,
        "vocab_size": text.vocab_size,
        "num_layers": text.num_layers,
        "kv_dim": text.kv_dim,
        "max_cache_length": capacity,
        "prefill_chunk": min(PREFILL_CHUNK, capacity),
        "audio_rows_per_window": config.audio.max_source_positions // 2,
        "audio_token_id": config.audio_token_id,
        "eos_token_ids": list(config.eos_token_ids),
        "default_max_new_tokens": min(config.max_new_tokens, capacity),
        "audio": audio,
        "tokens": {"audio": AUDIO_TOKEN, "message_start": "<|im_start|>", "message_end": "<|im_end|>"},
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
    })
    writer.add_bytes("tokenizer.json", tokenizer)
