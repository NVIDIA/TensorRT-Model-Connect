# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MusicFlamingo checkpoint configuration and audio geometry (standard library only)."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass

from .support import ARCHITECTURE, MODEL_TYPE

# Kernel width of both encoder convolutions.
CONV_KERNEL = 3
# Whisper-style front end of the checkpoint's WhisperFeatureExtractor.
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SECONDS = 30
MAX_AUDIO_WINDOWS = 40
# Bundle capacity (prompt plus generated tokens) when the request names none.
DEFAULT_MAX_SEQUENCE_LENGTH = 2048
# Rows of one prefill launch; longer prompts are prefilled in several launches.
PREFILL_MAX_ROWS = 512
# The runtime's load limits (runtime/runtime_config.cpp): widths, layer count, token ids and cache positions.
MAX_WIDTH = 32768
MAX_LAYERS = 128
MAX_INT32 = (1 << 31) - 1


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int


@dataclass(frozen=True)
class AudioConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    num_mel_bins: int
    max_source_positions: int


@dataclass(frozen=True)
class MusicFlamingoConfig:
    text: TextConfig
    audio: AudioConfig
    audio_token_id: int
    audio_bos_token_id: int
    audio_eos_token_id: int
    audio_rope_theta: float

    @property
    def audio_rotary_width(self) -> int:
        # The two axes each have one angle per pair of rotary channels.
        return 2 * (self.audio.hidden_size // 5)

    @property
    def mel_frames_per_chunk(self) -> int:
        return 2 * self.audio.max_source_positions

    @property
    def audio_tokens_per_chunk(self) -> int:
        return self.audio.max_source_positions // 2


def valid_audio_frames(samples: int) -> tuple[int, int]:
    """Unmasked convolution frames and retained average-pool rows."""
    if type(samples) is not int or not 0 <= samples <= SAMPLE_RATE * CHUNK_SECONDS:
        raise ValueError("Music Flamingo supports up to 30 seconds per clip")
    mel_frames = (samples + HOP_LENGTH - 1) // HOP_LENGTH
    conv_frames = (mel_frames + 1) // 2
    return conv_frames, conv_frames // 2


def load_json(text: str | bytes, what: str):
    """``json.loads`` that refuses an object repeating a key and the NaN / Infinity literals.

    The json module would keep the last of two equal keys and accept the non-standard literals.
    """
    def pairs(items: list) -> dict:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"musicflamingo {what} repeats the key {key!r}")
            result[key] = value
        return result

    def constant(name: str):
        raise ValueError(f"musicflamingo {what} holds the non-standard number {name}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _integer(source: dict, key: str, where: str, maximum: int = MAX_WIDTH) -> int:
    value = source.get(key)
    if type(value) is not int or not 0 < value <= maximum:
        raise ValueError(f"musicflamingo {where}.{key} must be an integer in [1, {maximum}], got {value!r}")
    return value


def _number(source: dict, key: str, where: str) -> float:
    value = source.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"musicflamingo {where}.{key} must be a positive number, got {value!r}")
    return float(value)


def _float32(source: dict, key: str, where: str) -> float:
    """A positive number that stays finite and nonzero once stored as float32 (a graph constant)."""
    value = _number(source, key, where)
    try:
        stored = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        stored = math.inf
    if not math.isfinite(stored) or stored <= 0.0:
        raise ValueError(f"musicflamingo {where}.{key} = {value!r} is not a positive finite float32 value")
    return stored


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"musicflamingo: {message}")


def _optional(source: dict, key: str, allowed, message: str) -> None:
    """An option that may be absent; when present it must be exactly ``allowed``, of the same JSON type
    (null, 0 or 1.0 do not stand for false or 1)."""
    if key in source:
        value = source[key]
        _require(type(value) is type(allowed) and value == allowed, f"{message} (got {value!r})")


def _rope_theta(text: dict) -> float:
    _require(text.get("rope_scaling") is None, "rope_scaling is not supported")
    if "rope_parameters" in text:
        parameters = text["rope_parameters"]
        _require(isinstance(parameters, dict) and parameters.keys() <= {"rope_type", "rope_theta"},
                 "text_config.rope_parameters must contain only rope_type and rope_theta")
        _optional(parameters, "rope_type", "default", "only the default rotary embedding is supported")
        return _number(parameters, "rope_theta", "text_config.rope_parameters")
    return _number(text, "rope_theta", "text_config")


def _check_rotary(theta: float, head_dim: int, positions: int) -> None:
    """Every inverse frequency ``theta ** (-2 i / head_dim)`` and the angle at the last position must be finite."""
    for index in range(0, head_dim, 2):
        try:
            angle = (positions - 1) / theta ** (index / head_dim)
        except (OverflowError, ZeroDivisionError):
            angle = math.inf
        _require(math.isfinite(angle), f"rope_theta {theta!r} gives non-finite rotary angles")


def parse_config(raw: dict) -> MusicFlamingoConfig:
    """Validate a MusicFlamingo ``config.json`` and return the fields the family uses."""
    _require(isinstance(raw, dict), "config.json must be an object")
    _require(raw.get("model_type") == MODEL_TYPE, f"model_type must be {MODEL_TYPE!r}")
    _require(raw.get("architectures") == [ARCHITECTURE], f"architectures must be [{ARCHITECTURE!r}]")
    quantized = sorted(key for key in ("quantization", "quantization_config") if key in raw)
    _require(not quantized, f"quantized checkpoints are not supported (config declares {quantized}); "
             "build the original floating-point checkpoint")
    text = raw.get("text_config")
    audio = raw.get("audio_config")
    _require(isinstance(text, dict) and isinstance(audio, dict),
             "text_config and audio_config are required")
    _require(text.get("model_type") == "qwen2", "text_config.model_type must be 'qwen2'")
    _optional(text, "hidden_act", "silu", "the decoder MLP must use silu")
    _optional(text, "attention_bias", True, "Qwen2 uses query, key and value biases")
    _optional(text, "mlp_bias", False, "decoder MLP biases are unsupported")
    _optional(text, "use_sliding_window", False, "sliding-window attention is unsupported")
    _optional(text, "use_mrope", False, "multidimensional rotary embedding is unsupported")
    _optional(text, "tie_word_embeddings", False, "tied output embeddings are unsupported")
    _optional(raw, "tie_word_embeddings", False, "tied output embeddings are unsupported")
    width = _integer({"hidden_size": 4096, **text}, "hidden_size", "text_config")
    heads = _integer({"num_attention_heads": 32, **text}, "num_attention_heads", "text_config")
    _require(width % heads == 0, "decoder width must divide evenly into attention heads")
    _optional(text, "head_dim", width // heads, "decoder head_dim must equal hidden_size / num_attention_heads")
    layers = _integer({"num_hidden_layers": 32, **text}, "num_hidden_layers", "text_config", MAX_LAYERS)
    _optional(text, "layer_types", ["full_attention"] * layers, "only full attention layers are supported")
    kv_heads = text.get("num_key_value_heads", 32)
    if kv_heads is None:
        kv_heads = heads
    text_config = TextConfig(
        hidden_size=width,
        intermediate_size=_integer(text, "intermediate_size", "text_config"),
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=_integer({"num_key_value_heads": kv_heads},
                                     "num_key_value_heads", "text_config"),
        head_dim=width // heads,
        vocab_size=_integer(text, "vocab_size", "text_config", MAX_WIDTH * 8),
        rms_norm_eps=_float32(text, "rms_norm_eps", "text_config"),
        rope_theta=_rope_theta(text),
        max_position_embeddings=_integer(text, "max_position_embeddings", "text_config", 32768),
    )
    _require(text_config.num_attention_heads % text_config.num_key_value_heads == 0,
             "attention heads must be a multiple of key/value heads")
    _require(text_config.num_attention_heads * text_config.head_dim <= MAX_WIDTH,
             f"decoder attention width must not exceed {MAX_WIDTH}")
    _require(text_config.head_dim % 2 == 0, "head_dim must be even for rotary embeddings")
    _check_rotary(text_config.rope_theta, text_config.head_dim, text_config.max_position_embeddings)
    _optional(raw, "vocab_size", text_config.vocab_size, "top-level and text vocab sizes differ")
    _optional(raw, "hidden_size", text_config.hidden_size, "top-level and text hidden sizes differ")

    _require(audio.get("model_type") == "audioflamingo3_encoder",
             "audio_config.model_type must be 'audioflamingo3_encoder'")
    _optional(audio, "activation_function", "gelu", "the encoder MLP must use gelu")
    _optional(audio, "scale_embedding", False, "scale_embedding is not supported")
    width = _integer(audio, "hidden_size", "audio_config")
    heads = _integer(audio, "num_attention_heads", "audio_config")
    _require(width % heads == 0, "encoder width must divide evenly into attention heads")
    audio_config = AudioConfig(
        hidden_size=width,
        intermediate_size=_integer(audio, "intermediate_size", "audio_config"),
        num_hidden_layers=_integer(audio, "num_hidden_layers", "audio_config", MAX_LAYERS),
        num_attention_heads=heads,
        head_dim=width // heads,
        num_mel_bins=_integer(audio, "num_mel_bins", "audio_config"),
        max_source_positions=_integer(audio, "max_source_positions", "audio_config"),
    )
    _require(audio_config.max_source_positions == 1500, "the encoder must accept 3000 mel frames")
    _require(audio_config.num_mel_bins == 128, "the encoder must accept 128 mel bins")
    _require(audio_config.hidden_size % 10 == 0, "audio rotary axes must contain complete pairs")
    _require(_integer(raw, "head_dim", "config") == audio_config.hidden_size,
             "audio rotary head_dim must equal the encoder width")
    _require(_float32(raw, "audio_frame_step", "config") == _float32(
        {"audio_frame_step": 0.01}, "audio_frame_step", "config"), "audio_frame_step must be 0.01")
    _require(_integer(raw, "max_position_embeddings", "config") == 1200,
             "audio rotary normalization requires 1200 positions")
    _require(raw.get("projector_bias", True) is True and raw.get("projector_hidden_act", "gelu") == "gelu",
             "the projector must use biased linear layers and GELU")
    audio_rope = raw.get(
        "rope_parameters", {"rope_type": "default", "rope_theta": 1200, "partial_rotary_factor": 0.2}
    )
    _require(isinstance(audio_rope, dict) and audio_rope.get("rope_type") == "default",
             "the audio rotary embedding must use default frequencies")
    _require(_number(audio_rope, "partial_rotary_factor", "rope_parameters") == 0.2,
             "audio partial_rotary_factor must be 0.2")
    theta = _float32(audio_rope, "rope_theta", "rope_parameters")
    _check_rotary(theta, audio_config.hidden_size // 5, 1200)
    ids = tuple(raw.get(key, default) for key, default in (
        ("audio_token_id", 151667), ("audio_bos_token_id", 151670), ("audio_eos_token_id", 151671)
    ))
    _require(all(type(token) is int and 0 <= token < text_config.vocab_size for token in ids),
             "audio token IDs must be integers within the vocabulary")
    _require(len(set(ids)) == 3, "audio placeholder and boundary tokens must be distinct")
    return MusicFlamingoConfig(text_config, audio_config, *ids, theta)


def expected_tensors(config: MusicFlamingoConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor of a Transformers MusicFlamingo checkpoint with its shape, derived from the configuration.

    Convolution kernels use the PyTorch ``[out, in, kernel]`` layout. The checkpoint must hold exactly these tensors.
    """
    audio, text = config.audio, config.text
    width, inner = audio.hidden_size, audio.intermediate_size
    shapes: dict[str, tuple[int, ...]] = {
        "audio_tower.conv1.weight": (width, audio.num_mel_bins, CONV_KERNEL),
        "audio_tower.conv1.bias": (width,),
        "audio_tower.conv2.weight": (width, width, CONV_KERNEL),
        "audio_tower.conv2.bias": (width,),
        "audio_tower.embed_positions.weight": (audio.max_source_positions, width),
        "audio_tower.layer_norm.weight": (width,),
        "audio_tower.layer_norm.bias": (width,),
        "multi_modal_projector.linear_1.weight": (text.hidden_size, width),
        "multi_modal_projector.linear_1.bias": (text.hidden_size,),
        "multi_modal_projector.linear_2.weight": (text.hidden_size, text.hidden_size),
        "multi_modal_projector.linear_2.bias": (text.hidden_size,),
        "language_model.model.embed_tokens.weight": (text.vocab_size, text.hidden_size),
        "language_model.model.norm.weight": (text.hidden_size,),
        "language_model.lm_head.weight": (text.vocab_size, text.hidden_size),
    }
    for index in range(audio.num_hidden_layers):
        prefix = f"audio_tower.layers.{index}"
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            shapes[f"{prefix}.{norm}.weight"] = (width,)
            shapes[f"{prefix}.{norm}.bias"] = (width,)
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{prefix}.self_attn.{projection}.weight"] = (width, width)
            if projection != "k_proj":
                shapes[f"{prefix}.self_attn.{projection}.bias"] = (width,)
        shapes[f"{prefix}.fc1.weight"] = (inner, width)
        shapes[f"{prefix}.fc1.bias"] = (inner,)
        shapes[f"{prefix}.fc2.weight"] = (width, inner)
        shapes[f"{prefix}.fc2.bias"] = (width,)
    hidden, query = text.hidden_size, text.num_attention_heads * text.head_dim
    kv = text.num_key_value_heads * text.head_dim
    for index in range(text.num_hidden_layers):
        prefix = f"language_model.model.layers.{index}"
        shapes[f"{prefix}.input_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.self_attn.q_proj.weight"] = (query, hidden)
        shapes[f"{prefix}.self_attn.k_proj.weight"] = (kv, hidden)
        shapes[f"{prefix}.self_attn.v_proj.weight"] = (kv, hidden)
        shapes[f"{prefix}.self_attn.q_proj.bias"] = (query,)
        shapes[f"{prefix}.self_attn.k_proj.bias"] = (kv,)
        shapes[f"{prefix}.self_attn.v_proj.bias"] = (kv,)
        shapes[f"{prefix}.self_attn.o_proj.weight"] = (hidden, query)
        shapes[f"{prefix}.mlp.gate_proj.weight"] = (text.intermediate_size, hidden)
        shapes[f"{prefix}.mlp.up_proj.weight"] = (text.intermediate_size, hidden)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (hidden, text.intermediate_size)
    return shapes


def validate_preprocessor(preprocessor: dict, config: MusicFlamingoConfig) -> None:
    """The front end the runtime implements must be the one the checkpoint declares."""
    _require(isinstance(preprocessor, dict) and preprocessor.get("processor_class") == "MusicFlamingoProcessor",
             "processor_config.json must declare MusicFlamingoProcessor")
    _require(_integer(preprocessor, "max_audio_len", "processor_config") == MAX_AUDIO_WINDOWS * CHUNK_SECONDS,
             "max_audio_len must match the audio window limit")
    for key, token in (("audio_token", "<sound>"), ("audio_bos_token", "<|sound_bos|>"),
                       ("audio_eos_token", "<|sound_eos|>")):
        _require(preprocessor.get(key) == token, f"processor_config.{key} must be {token!r}")
    preprocessor = preprocessor.get("feature_extractor")
    expected = {
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": config.audio.num_mel_bins,
        "sampling_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "chunk_length": CHUNK_SECONDS,
        "n_samples": SAMPLE_RATE * CHUNK_SECONDS,
        "nb_max_frames": config.mel_frames_per_chunk,
    }
    _require(isinstance(preprocessor, dict), "processor_config.feature_extractor must be an object")
    for key, value in expected.items():
        actual = preprocessor.get(key)
        # Exact JSON types: 400.0 or true are not the integers 400 or 1.
        _require(type(actual) is type(value) and actual == value,
                 f"processor_config.feature_extractor.{key} must be {value!r}, got {actual!r}")
    dither = preprocessor.get("dither", 0.0)
    _require(type(dither) in (int, float) and dither == 0.0, "dithered features are not supported")
    _require(preprocessor.get("do_normalize", False) is False, "normalized waveforms are not supported")
    # The native front end pads every clip with zeros on the right.
    padding_value = preprocessor.get("padding_value", 0.0)
    _require(type(padding_value) in (int, float) and padding_value == 0.0, "only zero padding is supported")
    _require(preprocessor.get("padding_side", "right") == "right", "only right padding is supported")
    _require(config.mel_frames_per_chunk * HOP_LENGTH == SAMPLE_RATE * CHUNK_SECONDS,
             "mel frames per chunk do not cover the 30 s chunk")
