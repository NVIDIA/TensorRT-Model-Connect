# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint configuration, mel filterbank, and vocabulary validation for Cohere ASR v2."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
SUPPORTED_TRANSCRIPT_MODES: tuple[str, ...] = ("verbatim", "clean")
PROMPT_LENGTH = 6
_BYTE_PIECE_RE = re.compile(r"\A<0x([0-9A-Fa-f]{2})>\Z")
_DEFAULT_MAX_TARGET_POSITIONS = 512
_MIN_TARGET_POSITIONS = 16
_MAX_TARGET_POSITIONS = 4096
_MAX_MEL_BINS = 2048
_MAX_SUBSAMPLING_FACTOR = 64
_MAX_VOCAB_SIZE = 524288
_MAX_ENCODER_LAYERS = 128
_MAX_DECODER_LAYERS = 128
_MAX_ATTENTION_HEADS = 128
_MAX_HEAD_DIM = 1024
_DEFAULT_DECODER_KV_HEADS = 4
_MIN_SAMPLING_RATE = 1000
_MAX_SAMPLING_RATE = 192000
_MAX_HOP_LENGTH = 8192
_MAX_N_FFT = 16384
_MAX_ENERGY_WINDOW_SAMPLES = 1048576
_MIN_MEL_FRAMES = 3
_MAX_MEL_FRAMES = 65536
_MAX_CHUNK_SAMPLES = 4 * 1024 * 1024  # caps padded waveform + dither scratch at ~32 MiB
_MAX_ENC_FRAMES = 16384
_DEFAULT_DITHER = 1e-5
_MAX_SUPPORTED_DITHER = 1e-4
_MAX_MEL_FILTER_BYTES = 8 * 1024 * 1024
_MAX_FRONTEND_MEL_OPS = 1 << 30
_MAX_CHECKPOINT_JSON_BYTES = 128 * 1024 * 1024
_MAX_RUNTIME_JSON_BYTES = 32 * 1024 * 1024
_DEFAULT_DECODER_HEAD_DIM = 128
_DEFAULT_RMS_NORM_EPS = 2.44140625e-10
_DEFAULT_ENCODER_MAX_POSITION_EMBEDDINGS = 5000
_DEFAULT_DECODER_MAX_POSITION_EMBEDDINGS = 4096


@dataclass(frozen=True)
class EncoderSpec:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_mel_bins: int
    subsampling_factor: int
    subsampling_conv_channels: int
    subsampling_conv_kernel_size: int
    subsampling_conv_stride: int
    conv_kernel_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    mlp_bias: bool = True


@dataclass(frozen=True)
class DecoderSpec:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int


@dataclass(frozen=True)
class FrontendSpec:
    feature_size: int
    sampling_rate: int
    hop_length: int
    n_fft: int
    win_length: int
    preemphasis: float
    dither: float
    max_audio_clip_s: float
    overlap_chunk_second: float
    max_chunk_samples: int
    overlap_samples: int
    min_energy_window_samples: int

    @property
    def max_mel_frames(self) -> int:
        return self.max_chunk_samples // self.hop_length + 1


@dataclass(frozen=True)
class PromptIds:
    decoder_start_id: int
    start_of_context_id: int
    start_of_transcript_id: int
    pnc_id: int
    verbatim_id: int
    clean_id: int
    unklang_id: int
    eos_id: int
    pad_id: int
    language_ids: dict[str, int]


@dataclass(frozen=True)
class ModelSpec:
    encoder: EncoderSpec
    decoder: DecoderSpec
    frontend: FrontendSpec
    prompt_ids: PromptIds
    max_target_positions: int
    max_enc_frames: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"cohere_asr_v2: {message}")


def _int_field(
    mapping: dict,
    key: str,
    *,
    minimum: int = 1,
    maximum: int | None = None,
    where: str,
) -> int:
    value = mapping.get(key)
    _require(
        type(value) is int and value >= minimum and (maximum is None or value <= maximum),
        f"{where}.{key} must be an integer in [{minimum}, {maximum if maximum is not None else 'inf'}]",
    )
    return value


def _float_field(mapping: dict, key: str, *, where: str) -> float:
    value = mapping.get(key)
    _require(
        type(value) in (int, float) and math.isfinite(float(value)),
        f"{where}.{key} must be a finite number",
    )
    return float(value)


def _no_duplicate_object_pairs(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"cohere_asr_v2: duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"cohere_asr_v2: missing required checkpoint file {path.name}")
    file_size = path.stat().st_size
    _require(
        file_size <= _MAX_CHECKPOINT_JSON_BYTES,
        f"{path.name} ({file_size} bytes) exceeds {_MAX_CHECKPOINT_JSON_BYTES}-byte metadata limit",
    )
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_object_pairs
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"cohere_asr_v2: invalid JSON in {path.name}: {error}") from error
    _require(isinstance(payload, dict), f"{path.name} must contain a JSON object")
    return payload


def _round_half_away_from_zero(value: float) -> int:
    frac, whole = math.modf(abs(value))
    rounded = int(whole) + (1 if frac >= 0.5 else 0)
    return -rounded if value < 0.0 else rounded


def subsampled_length(input_frames: int, spec: EncoderSpec) -> int:
    """Compute output frame count of the stride-2 Conv2D subsampler."""
    num_layers = int(round(math.log2(spec.subsampling_factor)))
    padding = (spec.subsampling_conv_kernel_size - 1) // 2
    add_pad = 2 * padding - spec.subsampling_conv_kernel_size
    length = input_frames
    for _ in range(num_layers):
        length = math.floor((length + add_pad) / spec.subsampling_conv_stride) + 1
    return int(length)


def _validate_rope(subconfig: dict, where: str) -> float:
    rope = subconfig.get("rope_parameters")
    if rope is None:
        rope = {"rope_type": "default", "rope_theta": subconfig.get("rope_theta", 10000.0)}
    _require(isinstance(rope, dict), f"{where}.rope_parameters must be an object")
    _require(rope.get("rope_type", "default") == "default", f"{where} only supports default RoPE")
    partial = rope.get("partial_rotary_factor", 1.0)
    _require(
        type(partial) in (int, float) and float(partial) == 1.0,
        f"{where} does not support partial rotary embeddings",
    )
    theta = _float_field(rope, "rope_theta", where=f"{where}.rope_parameters")
    _require(theta > 0.0, f"{where}.rope_parameters.rope_theta must be positive")
    return theta


def _validate_rope_angles(theta: float, head_dim: int, max_length: int, where: str) -> None:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        exponents = np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)
        inv_freq = 1.0 / (float(theta) ** exponents)
        max_pos = float(max(max_length - 1, 0))
        angles = (max_pos * inv_freq).astype(np.float32)
        cos_v = np.cos(angles)
        sin_v = np.sin(angles)
    _require(
        bool(
            np.isfinite(inv_freq).all()
            and np.isfinite(angles).all()
            and np.isfinite(cos_v).all()
            and np.isfinite(sin_v).all()
        ),
        f"{where} rope_theta produces non-finite RoPE angles in float32",
    )


def _load_encoder_spec(raw: dict) -> EncoderSpec:
    _require(isinstance(raw, dict), "config.json missing encoder_config")
    _require(
        raw.get("model_type", "cohere_asr_v2_encoder") == "cohere_asr_v2_encoder",
        "unsupported encoder_config.model_type",
    )
    hidden_size = _int_field(raw, "hidden_size", where="encoder_config")
    num_layers = _int_field(
        raw, "num_hidden_layers", minimum=1, maximum=_MAX_ENCODER_LAYERS, where="encoder_config"
    )
    num_heads = _int_field(
        raw, "num_attention_heads", minimum=1, maximum=_MAX_ATTENTION_HEADS, where="encoder_config"
    )
    num_kv_heads = (
        _int_field(raw, "num_key_value_heads", where="encoder_config")
        if raw.get("num_key_value_heads") is not None
        else num_heads
    )
    _require(
        num_heads == num_kv_heads,
        "encoder attention requires num_attention_heads == num_key_value_heads",
    )
    if raw.get("head_dim") is None:
        _require(
            hidden_size % num_heads == 0,
            "encoder hidden_size must be a multiple of num_attention_heads when head_dim is null",
        )
        head_dim = hidden_size // num_heads
    else:
        head_dim = _int_field(
            raw, "head_dim", minimum=2, maximum=_MAX_HEAD_DIM, where="encoder_config"
        )
    _require(
        2 <= head_dim <= _MAX_HEAD_DIM,
        f"encoder head_dim must be in [2, {_MAX_HEAD_DIM}]",
    )
    _require(
        num_heads * head_dim == hidden_size,
        "encoder head_dim * num_attention_heads must equal hidden_size",
    )
    _require(head_dim % 2 == 0, "encoder head_dim must be even for RoPE")
    intermediate_size = _int_field(raw, "intermediate_size", where="encoder_config")
    num_mel_bins = _int_field(
        raw, "num_mel_bins", minimum=1, maximum=_MAX_MEL_BINS, where="encoder_config"
    )
    subsampling_factor = _int_field(
        raw,
        "subsampling_factor",
        minimum=2,
        maximum=_MAX_SUBSAMPLING_FACTOR,
        where="encoder_config",
    )
    _require(
        subsampling_factor & (subsampling_factor - 1) == 0,
        "encoder subsampling_factor must be a power of two",
    )
    subsampling_channels = _int_field(raw, "subsampling_conv_channels", where="encoder_config")
    subsampling_kernel = _int_field(raw, "subsampling_conv_kernel_size", where="encoder_config")
    subsampling_stride = _int_field(
        raw, "subsampling_conv_stride", minimum=2, where="encoder_config"
    )
    _require(subsampling_stride == 2, "encoder subsampling_conv_stride must be 2")
    _require(subsampling_kernel % 2 == 1, "encoder subsampling_conv_kernel_size must be odd")
    _require(
        num_mel_bins % subsampling_factor == 0,
        "encoder num_mel_bins must be divisible by subsampling_factor",
    )
    conv_kernel = _int_field(raw, "conv_kernel_size", where="encoder_config")
    _require(conv_kernel % 2 == 1, "encoder conv_kernel_size must be odd")
    _require(raw.get("hidden_act", "silu") == "silu", "encoder hidden_act must be silu")
    canonical_sub_act = raw.get("subsampler_hidden_act", "silu")
    _require(canonical_sub_act == "silu", "encoder subsampler_hidden_act must be silu")
    if "subsampling_act" in raw:
        _require(
            raw["subsampling_act"] == canonical_sub_act,
            "encoder subsampling_act disagrees with subsampler_hidden_act",
        )
    mlp_bias = raw.get("mlp_bias", True)
    _require(isinstance(mlp_bias, bool), "encoder mlp_bias must be a boolean")
    _require(raw.get("attention_bias", False) is False, "encoder attention_bias must be false")
    _require(
        raw.get("attention_output_bias", True) is True, "encoder attention_output_bias must be true"
    )
    _require(raw.get("qk_norm", True) is True, "encoder qk_norm must be true")
    ff_scale = raw.get("feed_forward_residual_scale", 0.5)
    _require(
        type(ff_scale) in (int, float) and float(ff_scale) == 0.5,
        "encoder feed_forward_residual_scale must be 0.5",
    )
    _require(raw.get("convolution_bias", True) is True, "encoder convolution_bias must be true")
    rms_eps = (
        _float_field(raw, "rms_norm_eps", where="encoder_config")
        if "rms_norm_eps" in raw
        else _DEFAULT_RMS_NORM_EPS
    )
    rms_eps_f32 = float(np.float32(rms_eps))
    _require(
        rms_eps > 0.0 and math.isfinite(rms_eps_f32) and rms_eps_f32 > 0.0,
        "encoder rms_norm_eps must remain finite and strictly positive in float32",
    )
    rope_theta = _validate_rope(raw, "encoder_config")
    max_pos = (
        _int_field(raw, "max_position_embeddings", where="encoder_config")
        if "max_position_embeddings" in raw
        else _DEFAULT_ENCODER_MAX_POSITION_EMBEDDINGS
    )
    return EncoderSpec(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        num_mel_bins=num_mel_bins,
        subsampling_factor=subsampling_factor,
        subsampling_conv_channels=subsampling_channels,
        subsampling_conv_kernel_size=subsampling_kernel,
        subsampling_conv_stride=subsampling_stride,
        conv_kernel_size=conv_kernel,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_pos,
        mlp_bias=mlp_bias,
    )


def _load_decoder_spec(raw: dict) -> DecoderSpec:
    _require(isinstance(raw, dict), "config.json missing decoder_config")
    _require(
        raw.get("model_type", "cohere_asr_v2_decoder") == "cohere_asr_v2_decoder",
        "unsupported decoder_config.model_type",
    )
    vocab_size = _int_field(
        raw, "vocab_size", minimum=256, maximum=_MAX_VOCAB_SIZE, where="decoder_config"
    )
    hidden_size = _int_field(raw, "hidden_size", where="decoder_config")
    num_layers = _int_field(
        raw, "num_hidden_layers", minimum=1, maximum=_MAX_DECODER_LAYERS, where="decoder_config"
    )
    num_heads = _int_field(
        raw,
        "num_attention_heads",
        minimum=1,
        maximum=_MAX_ATTENTION_HEADS,
        where="decoder_config",
    )
    if "num_key_value_heads" not in raw:
        num_kv_heads = _DEFAULT_DECODER_KV_HEADS
    elif raw["num_key_value_heads"] is None:
        num_kv_heads = num_heads
    else:
        num_kv_heads = _int_field(
            raw, "num_key_value_heads", minimum=1, maximum=num_heads, where="decoder_config"
        )
    _require(
        1 <= num_kv_heads <= num_heads and num_heads % num_kv_heads == 0,
        "decoder num_attention_heads must be a multiple of num_key_value_heads",
    )
    if "head_dim" not in raw:
        head_dim = _DEFAULT_DECODER_HEAD_DIM
    elif raw["head_dim"] is None:
        _require(
            hidden_size % num_heads == 0,
            "decoder hidden_size must be a multiple of num_attention_heads when head_dim is null",
        )
        head_dim = hidden_size // num_heads
    else:
        head_dim = _int_field(
            raw, "head_dim", minimum=2, maximum=_MAX_HEAD_DIM, where="decoder_config"
        )
    _require(
        2 <= head_dim <= _MAX_HEAD_DIM,
        f"decoder head_dim must be in [2, {_MAX_HEAD_DIM}]",
    )
    _require(
        num_heads * head_dim == hidden_size,
        "decoder head_dim * num_attention_heads must equal hidden_size",
    )
    _require(head_dim % 2 == 0, "decoder head_dim must be even for RoPE")
    intermediate_size = _int_field(raw, "intermediate_size", where="decoder_config")
    _require(raw.get("hidden_act", "silu") == "silu", "decoder hidden_act must be silu")
    _require(raw.get("mlp_bias", False) is False, "decoder mlp_bias must be false")
    _require(raw.get("attention_bias", False) is False, "decoder attention_bias must be false")
    _require(raw.get("sliding_window") is None, "decoder sliding_window is not supported")
    rms_eps = (
        _float_field(raw, "rms_norm_eps", where="decoder_config")
        if "rms_norm_eps" in raw
        else _DEFAULT_RMS_NORM_EPS
    )
    rms_eps_f32 = float(np.float32(rms_eps))
    _require(
        rms_eps > 0.0 and math.isfinite(rms_eps_f32) and rms_eps_f32 > 0.0,
        "decoder rms_norm_eps must remain finite and strictly positive in float32",
    )
    rope_theta = _validate_rope(raw, "decoder_config")
    max_pos = (
        _int_field(
            raw, "max_position_embeddings", minimum=_MIN_TARGET_POSITIONS, where="decoder_config"
        )
        if "max_position_embeddings" in raw
        else _DEFAULT_DECODER_MAX_POSITION_EMBEDDINGS
    )
    return DecoderSpec(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_pos,
    )


def _load_frontend_spec(raw: dict, encoder: EncoderSpec) -> FrontendSpec:
    _require(
        raw.get("feature_extractor_type") == "CohereAsrFeatureExtractor",
        "preprocessor_config.json must declare feature_extractor_type=CohereAsrFeatureExtractor",
    )
    feature_size = _int_field(
        raw, "feature_size", minimum=1, maximum=_MAX_MEL_BINS, where="preprocessor_config"
    )
    _require(
        feature_size == encoder.num_mel_bins,
        "preprocessor feature_size must match encoder num_mel_bins",
    )
    sampling_rate = _int_field(
        raw,
        "sampling_rate",
        minimum=_MIN_SAMPLING_RATE,
        maximum=_MAX_SAMPLING_RATE,
        where="preprocessor_config",
    )
    hop_length = _int_field(
        raw, "hop_length", minimum=1, maximum=_MAX_HOP_LENGTH, where="preprocessor_config"
    )
    n_fft = _int_field(raw, "n_fft", minimum=2, maximum=_MAX_N_FFT, where="preprocessor_config")
    _require(n_fft & (n_fft - 1) == 0, "preprocessor n_fft must be a power of two")
    _require(
        feature_size * (n_fft // 2 + 1) * 4 <= _MAX_MEL_FILTER_BYTES,
        f"preprocessor mel filterbank exceeds runtime {_MAX_MEL_FILTER_BYTES}-byte cap",
    )
    win_length = _int_field(
        raw, "win_length", minimum=2, maximum=n_fft, where="preprocessor_config"
    )
    preemphasis = _float_field(raw, "preemphasis", where="preprocessor_config")
    _require(0.0 <= preemphasis < 1.0, "preprocessor preemphasis must be in [0, 1)")
    padding_value = _float_field(raw, "padding_value", where="preprocessor_config")
    _require(padding_value == 0.0, "preprocessor padding_value must be 0.0")
    dither = (
        _float_field(raw, "dither", where="preprocessor_config")
        if "dither" in raw
        else _DEFAULT_DITHER
    )
    _require(
        0.0 <= dither <= _MAX_SUPPORTED_DITHER,
        f"preprocessor dither must be in [0, {_MAX_SUPPORTED_DITHER}]",
    )
    max_audio_clip_s = _float_field(raw, "max_audio_clip_s", where="preprocessor_config")
    _require(max_audio_clip_s > 0.0, "preprocessor max_audio_clip_s must be positive")
    overlap_chunk_second = _float_field(raw, "overlap_chunk_second", where="preprocessor_config")
    _require(
        0.0 <= overlap_chunk_second < max_audio_clip_s,
        "preprocessor overlap_chunk_second must be in [0, max_audio_clip_s)",
    )
    min_chunk_samples = 4 * hop_length
    max_chunk_samples_limit = min((_MAX_MEL_FRAMES - 1) * hop_length, _MAX_CHUNK_SAMPLES)
    raw_max_samples = max_audio_clip_s * sampling_rate
    _require(
        math.isfinite(raw_max_samples)
        and min_chunk_samples <= raw_max_samples <= max_chunk_samples_limit,
        f"preprocessor max_audio_clip_s * sampling_rate must be in "
        f"[{min_chunk_samples}, {max_chunk_samples_limit}]",
    )
    max_chunk_samples = _round_half_away_from_zero(raw_max_samples)
    _require(
        min_chunk_samples <= max_chunk_samples <= max_chunk_samples_limit,
        f"preprocessor max_chunk_samples must be in [{min_chunk_samples}, {max_chunk_samples_limit}]",
    )
    raw_overlap_samples = overlap_chunk_second * sampling_rate
    max_overlap_samples = max_chunk_samples // 2
    _require(
        math.isfinite(raw_overlap_samples) and 0.0 <= raw_overlap_samples <= max_overlap_samples,
        "preprocessor overlap_chunk_second * sampling_rate must be in [0, max_chunk_samples // 2]",
    )
    overlap_samples = _round_half_away_from_zero(raw_overlap_samples)
    _require(
        0 <= overlap_samples <= max_overlap_samples,
        "preprocessor overlap_samples must be in [0, max_chunk_samples // 2]",
    )
    max_mel_frames = max_chunk_samples // hop_length + 1
    _require(
        _MIN_MEL_FRAMES <= max_mel_frames <= _MAX_MEL_FRAMES,
        f"derived max_mel_frames ({max_mel_frames}) must be in [{_MIN_MEL_FRAMES}, {_MAX_MEL_FRAMES}]",
    )
    mel_ops = max_mel_frames * (n_fft // 2 + 1) * feature_size
    fft_ops = max_mel_frames * n_fft * (n_fft.bit_length() - 1)
    frontend_work_ops = mel_ops + fft_ops
    _require(
        frontend_work_ops <= _MAX_FRONTEND_MEL_OPS,
        f"frontend FFT+mel work ({frontend_work_ops} ops) exceeds supported limit "
        f"({_MAX_FRONTEND_MEL_OPS})",
    )
    min_energy_window_samples = (
        _int_field(
            raw,
            "min_energy_window_samples",
            minimum=1,
            maximum=_MAX_ENERGY_WINDOW_SAMPLES,
            where="feature_extractor",
        )
        if "min_energy_window_samples" in raw
        else 1600
    )
    return FrontendSpec(
        feature_size=feature_size,
        sampling_rate=sampling_rate,
        hop_length=hop_length,
        n_fft=n_fft,
        win_length=win_length,
        preemphasis=preemphasis,
        dither=dither,
        max_audio_clip_s=max_audio_clip_s,
        overlap_chunk_second=overlap_chunk_second,
        max_chunk_samples=max_chunk_samples,
        overlap_samples=overlap_samples,
        min_energy_window_samples=min_energy_window_samples,
    )


def load_vocabulary(
    tokenizer_path: Path, vocab_size: int
) -> tuple[list[str], list[int], dict[str, int]]:
    """Extract ordered vocabulary pieces, special IDs, and piece->id map from tokenizer.json."""
    raw = read_json(tokenizer_path)
    if "version" in raw:
        _require(raw["version"] == "1.0", "tokenizer.json version must be '1.0'")
    model = raw.get("model")
    _require(isinstance(model, dict), "tokenizer.json missing model object")
    _require(model.get("type") == "BPE", "tokenizer.json must use a BPE model")
    vocab = model.get("vocab")
    _require(
        isinstance(vocab, dict) and len(vocab) == vocab_size,
        f"tokenizer.json vocab size must equal {vocab_size}",
    )
    pieces: list[str | None] = [None] * vocab_size
    for piece, idx in vocab.items():
        _require(
            isinstance(piece, str)
            and type(idx) is int
            and 0 <= idx < vocab_size
            and pieces[idx] is None,
            "tokenizer.json vocab must map strings bijectively to 0..vocab_size-1",
        )
        pieces[idx] = piece

    _require(
        model.get("continuing_subword_prefix") in (None, "")
        and model.get("end_of_word_suffix") in (None, ""),
        "tokenizer.json BPE continuing_subword_prefix and end_of_word_suffix must be empty or null",
    )
    merges = model.get("merges")
    _require(isinstance(merges, list), "tokenizer.json model.merges must be a list")
    merge_kind: type | None = None
    for entry in merges:
        if isinstance(entry, str):
            _require(
                merge_kind in (None, str),
                "tokenizer.json model.merges mixes string and pair formats",
            )
            merge_kind = str
            if entry.startswith("#version"):
                continue
            parts = entry.split(" ")
            _require(
                len(parts) == 2, "tokenizer.json string merge must have two space-separated tokens"
            )
            left, right = parts
        elif isinstance(entry, list):
            _require(
                merge_kind in (None, list),
                "tokenizer.json model.merges mixes string and pair formats",
            )
            merge_kind = list
            _require(
                len(entry) == 2 and isinstance(entry[0], str) and isinstance(entry[1], str),
                "tokenizer.json pair merge must be a two-string list",
            )
            left, right = entry[0], entry[1]
        else:
            raise ValueError(
                "cohere_asr_v2: tokenizer.json model.merges entry has unsupported type"
            )
        _require(
            left in vocab and right in vocab and (left + right) in vocab,
            f"tokenizer.json merge ({left!r}, {right!r}) references missing vocab piece",
        )

    special_ids: set[int] = set()
    seen_added_ids: set[int] = set()
    added = raw.get("added_tokens", [])
    _require(isinstance(added, list), "tokenizer.json added_tokens must be a list")
    for entry in added:
        _require(isinstance(entry, dict), "tokenizer.json added_tokens entries must be objects")
        idx = entry.get("id")
        content = entry.get("content")
        special = entry.get("special", False)
        _require(
            type(idx) is int and 0 <= idx < vocab_size and pieces[idx] == content,
            "tokenizer.json added_tokens entry does not match vocab",
        )
        _require(
            idx not in seen_added_ids,
            f"tokenizer.json added_tokens contains duplicate id {idx}",
        )
        _require(
            isinstance(special, bool),
            f"tokenizer.json added_tokens[{idx}].special must be a boolean",
        )
        seen_added_ids.add(idx)
        if special:
            special_ids.add(idx)

    # Validate decoder pipeline matches SentencePiece BPE with ByteFallback.
    decoder = raw.get("decoder")
    _require(
        isinstance(decoder, dict) and decoder.get("type") == "Sequence",
        "tokenizer.json decoder must be a Sequence",
    )
    steps = decoder.get("decoders")
    _require(
        isinstance(steps, list)
        and len(steps) == 4
        and all(isinstance(step, dict) for step in steps)
        and [step.get("type") for step in steps] == ["Replace", "ByteFallback", "Fuse", "Strip"],
        "tokenizer.json decoder sequence must be [Replace, ByteFallback, Fuse, Strip]",
    )
    _require(
        steps[0].get("pattern") == {"String": "\u2581"} and steps[0].get("content") == " ",
        "tokenizer.json Replace decoder must map U+2581 to ASCII space",
    )
    _require(
        steps[3].get("content") == " "
        and _int_field(steps[3], "start", minimum=0, where="tokenizer.json Strip decoder") == 1
        and _int_field(steps[3], "stop", minimum=0, where="tokenizer.json Strip decoder") == 0,
        "tokenizer.json Strip decoder must strip 1 leading space",
    )

    # Check that byte-fallback markers only appear on well-formed <0xNN> entries.
    byte_values: set[int] = set()
    for piece in pieces:
        assert piece is not None
        match = _BYTE_PIECE_RE.fullmatch(piece)
        if match:
            byte_values.add(int(match.group(1), 16))
    _require(
        len(byte_values) == 256, "tokenizer.json must define all 256 <0xNN> byte-fallback pieces"
    )

    ordered = [piece for piece in pieces if piece is not None]
    return ordered, sorted(special_ids), {piece: i for i, piece in enumerate(ordered)}


def _load_prompt_ids(config: dict, piece_to_id: dict[str, int], special_ids: set[int]) -> PromptIds:
    def lookup(piece: str, *, require_special: bool = True) -> int:
        _require(piece in piece_to_id, f"tokenizer.json missing required prompt piece {piece!r}")
        token_id = piece_to_id[piece]
        if require_special:
            _require(
                token_id in special_ids,
                f"tokenizer.json control piece {piece!r} (id={token_id}) must be marked special",
            )
        return token_id

    decoder_start_id = lookup("\u2581", require_special=False)
    start_of_context_id = lookup("<|startofcontext|>")
    start_of_transcript_id = lookup("<|startoftranscript|>")
    pnc_id = lookup("<|pnc|>")
    verbatim_id = lookup("<|verbatim|>")
    clean_id = lookup("<|clean|>")
    unklang_id = lookup("<|unklang|>")
    eos_id = lookup("<|endoftext|>")
    pad_id = lookup("<pad>")

    _require(
        _int_field(config, "decoder_start_token_id", minimum=0, where="config.json")
        == decoder_start_id,
        "config.json decoder_start_token_id disagrees with tokenizer U+2581",
    )
    _require(
        _int_field(config, "bos_token_id", minimum=0, where="config.json")
        == start_of_transcript_id,
        "config.json bos_token_id disagrees with tokenizer <|startoftranscript|>",
    )
    _require(
        _int_field(config, "eos_token_id", minimum=0, where="config.json") == eos_id,
        "config.json eos_token_id disagrees with tokenizer <|endoftext|>",
    )
    _require(
        _int_field(config, "pad_token_id", minimum=0, where="config.json") == pad_id,
        "config.json pad_token_id disagrees with tokenizer <pad>",
    )

    language_ids = {lang: lookup(f"<|{lang}|>") for lang in SUPPORTED_LANGUAGES}
    return PromptIds(
        decoder_start_id=decoder_start_id,
        start_of_context_id=start_of_context_id,
        start_of_transcript_id=start_of_transcript_id,
        pnc_id=pnc_id,
        verbatim_id=verbatim_id,
        clean_id=clean_id,
        unklang_id=unklang_id,
        eos_id=eos_id,
        pad_id=pad_id,
        language_ids=language_ids,
    )


_GEN_CONFIG_METADATA_KEYS = frozenset(
    {
        "_from_model_config",
        "transformers_version",
        "output_attentions",
        "output_hidden_states",
        "max_length",
        "bos_token_id",
        "decoder_start_token_id",
        "eos_token_id",
        "pad_token_id",
        "do_sample",
        "num_beams",
        "num_return_sequences",
        "no_repeat_ngram_size",
        "encoder_no_repeat_ngram_size",
        "min_length",
        "min_new_tokens",
        "repetition_penalty",
        "length_penalty",
        "temperature",
        "suppress_tokens",
        "begin_suppress_tokens",
        "bad_words_ids",
        "force_words_ids",
        "forced_decoder_ids",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "max_new_tokens",
        "renormalize_logits",
        "use_cache",
        "sequence_bias",
        "stop_strings",
        "top_k",
        "top_p",
        "typical_p",
        "epsilon_cutoff",
        "eta_cutoff",
        "diversity_penalty",
        "encoder_repetition_penalty",
        "exponential_decay_length_penalty",
        "early_stopping",
        "max_time",
    }
)


def _validate_generation_config(gen_config: dict, prompt_ids: PromptIds) -> None:
    """Reject generation_config.json constraints that native greedy argmax does not honor."""
    for key, val in gen_config.items():
        if key not in _GEN_CONFIG_METADATA_KEYS and val is not None:
            _require(
                False,
                f"generation_config.json key {key!r} is not supported by native greedy decoding",
            )
    token_checks = (
        ("bos_token_id", prompt_ids.start_of_transcript_id),
        ("decoder_start_token_id", prompt_ids.decoder_start_id),
        ("eos_token_id", prompt_ids.eos_id),
        ("pad_token_id", prompt_ids.pad_id),
    )
    for key, expected in token_checks:
        if key in gen_config:
            _require(
                _int_field(gen_config, key, minimum=0, where="generation_config") == expected,
                f"generation_config.json {key} disagrees with checkpoint prompt IDs",
            )

    if "do_sample" in gen_config and gen_config["do_sample"] is not None:
        _require(
            gen_config["do_sample"] is False,
            "generation_config.json do_sample=true is not supported (greedy decoding only)",
        )
    for key in ("num_beams", "num_return_sequences"):
        if key in gen_config and gen_config[key] is not None:
            _require(
                _int_field(gen_config, key, minimum=1, where="generation_config") == 1,
                f"generation_config.json {key} must be 1 (greedy decoding only)",
            )
    for key in (
        "no_repeat_ngram_size",
        "encoder_no_repeat_ngram_size",
        "min_length",
        "min_new_tokens",
    ):
        if key in gen_config and gen_config[key] is not None:
            _require(
                _int_field(gen_config, key, minimum=0, where="generation_config") == 0,
                f"generation_config.json {key} is not supported by native greedy decoding",
            )
    for key in (
        "repetition_penalty",
        "length_penalty",
        "temperature",
        "top_p",
        "typical_p",
        "encoder_repetition_penalty",
    ):
        if key in gen_config and gen_config[key] is not None:
            _require(
                _float_field(gen_config, key, where="generation_config") == 1.0,
                f"generation_config.json {key} must be 1.0 (unrestricted greedy decoding)",
            )
    for key in ("epsilon_cutoff", "eta_cutoff", "diversity_penalty"):
        if key in gen_config and gen_config[key] is not None:
            _require(
                _float_field(gen_config, key, where="generation_config") == 0.0,
                f"generation_config.json {key} must be 0.0 (unrestricted greedy decoding)",
            )
    if "top_k" in gen_config and gen_config["top_k"] is not None:
        _require(
            _int_field(gen_config, "top_k", minimum=0, where="generation_config") in (0, 50),
            "generation_config.json non-default top_k is not supported",
        )
    for key in (
        "suppress_tokens",
        "begin_suppress_tokens",
        "bad_words_ids",
        "force_words_ids",
        "forced_decoder_ids",
        "stop_strings",
    ):
        if key in gen_config and gen_config[key] is not None:
            _require(
                isinstance(gen_config[key], list) and len(gen_config[key]) == 0,
                f"generation_config.json {key} is not supported by native greedy decoding",
            )
    if "sequence_bias" in gen_config and gen_config["sequence_bias"] is not None:
        _require(
            isinstance(gen_config["sequence_bias"], dict) and len(gen_config["sequence_bias"]) == 0,
            "generation_config.json sequence_bias is not supported by native greedy decoding",
        )
    for key in (
        "forced_bos_token_id",
        "forced_eos_token_id",
        "max_new_tokens",
        "exponential_decay_length_penalty",
        "max_time",
    ):
        if key in gen_config:
            _require(
                gen_config[key] is None,
                f"generation_config.json {key} is not supported by native greedy decoding",
            )
    for key in ("renormalize_logits", "early_stopping"):
        if key in gen_config and gen_config[key] is not None:
            _require(
                gen_config[key] is False,
                f"generation_config.json {key} is not supported",
            )
    if "use_cache" in gen_config and gen_config["use_cache"] is not None:
        _require(
            gen_config["use_cache"] is True,
            "generation_config.json use_cache=false is not supported",
        )


def slaney_mel_filterbank(
    *,
    num_frequency_bins: int,
    num_mel_filters: int,
    sampling_rate: int,
    min_frequency: float = 0.0,
    max_frequency: float | None = None,
) -> np.ndarray:
    """Compute Slaney-scale area-normalized mel filterbank [num_mel_filters, num_frequency_bins].

    Adapted from ``transformers.audio_utils.mel_filter_bank(..., norm="slaney",
    mel_scale="slaney", dtype=np.float32).T`` (v5.27.0, Apache-2.0; see ``NOTICE``).
    """
    if max_frequency is None:
        max_frequency = sampling_rate / 2.0

    def hz_to_mel(freq: float) -> float:
        min_log_hz = 1000.0
        min_log_mel = 15.0
        logstep = 27.0 / math.log(6.4)
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) * logstep
        return 3.0 * freq / 200.0

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        min_log_hz = 1000.0
        min_log_mel = 15.0
        logstep = math.log(6.4) / 27.0
        freqs = 200.0 * mels / 3.0
        log_region = mels >= min_log_mel
        freqs[log_region] = min_log_hz * np.exp(logstep * (mels[log_region] - min_log_mel))
        return freqs

    mel_freqs = np.linspace(hz_to_mel(min_frequency), hz_to_mel(max_frequency), num_mel_filters + 2)
    filter_freqs = mel_to_hz(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes)).astype(np.float32)

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    filters *= np.expand_dims(enorm, 0)
    return np.ascontiguousarray(filters.T, dtype=np.float32)


def load_checkpoint_spec(
    model_dir: Path,
    *,
    max_sequence_length: int | None = None,
) -> tuple[ModelSpec, list[str], list[int]]:
    """Validate all checkpoint metadata and return (ModelSpec, vocab_pieces, special_ids)."""
    config = read_json(model_dir / "config.json")
    _require(
        config.get("model_type") == "cohere_asr_v2", "config.json model_type must be cohere_asr_v2"
    )
    architectures = config.get("architectures")
    if architectures is not None:
        _require(
            isinstance(architectures, list)
            and "CohereAsrV2ForConditionalGeneration" in architectures,
            "config.json architectures must include CohereAsrV2ForConditionalGeneration",
        )
    _require(config.get("tie_word_embeddings", True) is True, "tie_word_embeddings must be true")

    encoder = _load_encoder_spec(config.get("encoder_config"))
    decoder = _load_decoder_spec(config.get("decoder_config"))
    top_vocab = config.get("vocab_size")
    if top_vocab is not None:
        _require(
            type(top_vocab) is int and top_vocab == decoder.vocab_size,
            "top-level vocab_size must be an integer matching decoder_config.vocab_size",
        )

    processor_path = model_dir / "processor_config.json"
    preproc_path = model_dir / "preprocessor_config.json"
    if processor_path.is_file():
        processor_raw = read_json(processor_path)
        fe_raw = processor_raw.get("feature_extractor")
        _require(isinstance(fe_raw, dict), "processor_config.json missing feature_extractor object")
        expected_template = [
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ]
        if "prompt_template" in processor_raw:
            _require(
                processor_raw["prompt_template"] == expected_template,
                "processor_config.json prompt_template disagrees with supported 6-token prompt",
            )
        if "prompt_slots" in processor_raw:
            slots = processor_raw["prompt_slots"]
            _require(
                isinstance(slots, dict), "processor_config.json prompt_slots must be an object"
            )
            lang_slot = slots.get("language", {})
            mode_slot = slots.get("transcript_mode", {})
            _require(
                isinstance(lang_slot, dict)
                and tuple(lang_slot.get("values", ())) == SUPPORTED_LANGUAGES
                and lang_slot.get("auto") == "unklang"
                and lang_slot.get("default") is None,
                "processor_config.json language slot disagrees with supported languages or default",
            )
            _require(
                isinstance(mode_slot, dict)
                and mode_slot.get("values") == ["verbatim", "clean"]
                and mode_slot.get("default", "verbatim") == "verbatim",
                "processor_config.json transcript_mode slot must be ['verbatim', 'clean'] with default 'verbatim'",
            )
    elif preproc_path.is_file():
        fe_raw = read_json(preproc_path)
    else:
        raise FileNotFoundError(
            "cohere_asr_v2: missing required processor_config.json or preprocessor_config.json"
        )
    frontend = _load_frontend_spec(fe_raw, encoder)
    pieces, special_ids, piece_to_id = load_vocabulary(
        model_dir / "tokenizer.json", decoder.vocab_size
    )
    prompt_ids = _load_prompt_ids(config, piece_to_id, set(special_ids))

    max_supported_target = min(decoder.max_position_embeddings, _MAX_TARGET_POSITIONS)
    default_max_target = min(_DEFAULT_MAX_TARGET_POSITIONS, max_supported_target)
    gen_config = read_json(model_dir / "generation_config.json")
    _validate_generation_config(gen_config, prompt_ids)
    if "max_length" in gen_config:
        gen_max = _int_field(
            gen_config, "max_length", minimum=_MIN_TARGET_POSITIONS, where="generation_config"
        )
        if max_sequence_length is None:
            _require(
                gen_max <= max_supported_target,
                f"generation_config.max_length ({gen_max}) exceeds supported limit "
                f"({max_supported_target})",
            )
            default_max_target = gen_max

    if max_sequence_length is None:
        max_target = default_max_target
    else:
        _require(
            type(max_sequence_length) is int
            and _MIN_TARGET_POSITIONS <= max_sequence_length <= max_supported_target,
            f"max_sequence_length must be an integer in [{_MIN_TARGET_POSITIONS}, "
            f"{max_supported_target}]",
        )
        max_target = max_sequence_length

    max_enc_frames = subsampled_length(frontend.max_mel_frames, encoder)
    _require(
        1 <= max_enc_frames <= min(encoder.max_position_embeddings, _MAX_ENC_FRAMES),
        f"max encoder frames ({max_enc_frames}) exceeds supported limit "
        f"({min(encoder.max_position_embeddings, _MAX_ENC_FRAMES)})",
    )
    _validate_rope_angles(encoder.rope_theta, encoder.head_dim, max_enc_frames, "encoder_config")
    _validate_rope_angles(decoder.rope_theta, decoder.head_dim, max_target, "decoder_config")

    spec = ModelSpec(
        encoder=encoder,
        decoder=decoder,
        frontend=frontend,
        prompt_ids=prompt_ids,
        max_target_positions=max_target,
        max_enc_frames=max_enc_frames,
    )
    runtime_payload = {
        "version": 1,
        "cache_dtype": "bf16",
        "prompt_length": PROMPT_LENGTH,
        "max_target_positions": spec.max_target_positions,
        "max_enc_frames": spec.max_enc_frames,
        "encoder": {
            "num_mel_bins": spec.encoder.num_mel_bins,
            "subsampling_factor": spec.encoder.subsampling_factor,
        },
        "decoder": {
            "vocab_size": spec.decoder.vocab_size,
            "num_layers": spec.decoder.num_hidden_layers,
            "num_attention_heads": spec.decoder.num_attention_heads,
            "num_key_value_heads": spec.decoder.num_key_value_heads,
            "head_dim": spec.decoder.head_dim,
        },
        "frontend": {
            "feature_size": spec.frontend.feature_size,
            "sampling_rate": spec.frontend.sampling_rate,
            "hop_length": spec.frontend.hop_length,
            "n_fft": spec.frontend.n_fft,
            "win_length": spec.frontend.win_length,
            "preemphasis": spec.frontend.preemphasis,
            "dither": spec.frontend.dither,
            "max_audio_clip_s": spec.frontend.max_audio_clip_s,
            "overlap_chunk_second": spec.frontend.overlap_chunk_second,
            "max_chunk_samples": spec.frontend.max_chunk_samples,
            "overlap_samples": spec.frontend.overlap_samples,
            "min_energy_window_samples": spec.frontend.min_energy_window_samples,
            "max_mel_frames": spec.frontend.max_mel_frames,
        },
        "prompt_ids": {
            "decoder_start_id": spec.prompt_ids.decoder_start_id,
            "start_of_context_id": spec.prompt_ids.start_of_context_id,
            "start_of_transcript_id": spec.prompt_ids.start_of_transcript_id,
            "pnc_id": spec.prompt_ids.pnc_id,
            "verbatim_id": spec.prompt_ids.verbatim_id,
            "clean_id": spec.prompt_ids.clean_id,
            "unklang_id": spec.prompt_ids.unklang_id,
            "eos_id": spec.prompt_ids.eos_id,
            "pad_id": spec.prompt_ids.pad_id,
            "language_ids": spec.prompt_ids.language_ids,
        },
        "special_ids": special_ids,
        "pieces": pieces,
    }
    runtime_bytes = 0
    encoder_json = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False)
    for chunk in encoder_json.iterencode(runtime_payload):
        runtime_bytes += len(chunk.encode("utf-8"))
        _require(
            runtime_bytes <= _MAX_RUNTIME_JSON_BYTES,
            "serialized runtime.json exceeds 32 MiB native loader limit",
        )
    return spec, pieces, special_ids
