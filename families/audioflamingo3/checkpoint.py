# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audio Flamingo 3 checkpoint reading: config validation and safetensors tensors."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

# Registers the NumPy bfloat16 dtype that safetensors returns for BF16 tensors.
import ml_dtypes
import numpy as np
from safetensors import safe_open

from .checkpoint_contract import require_unquantized

BFLOAT16 = np.dtype(ml_dtypes.bfloat16)
ARCHITECTURE = "AudioFlamingo3ForConditionalGeneration"


@dataclass(frozen=True)
class AudioConfig:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_mel_bins: int
    max_source_positions: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim


@dataclass(frozen=True)
class ModelConfig:
    audio: AudioConfig
    text: TextConfig
    audio_token_id: int
    eos_token_ids: tuple[int, ...]
    max_new_tokens: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"audioflamingo3: {message}")


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"{path.name} must contain one JSON object")
    return value


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or not 0 < value <= 0x7FFFFFFF:
        raise ValueError(f"audioflamingo3: {name} must be a positive 32-bit integer")
    return value


def _positive_real(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"audioflamingo3: {name} must be positive and finite")
    if not np.finfo(np.float32).smallest_subnormal <= value <= np.finfo(np.float32).max:
        raise ValueError(f"audioflamingo3: {name} must be representable as a positive FP32 value")
    return float(value)


def _audio_config(raw: dict) -> AudioConfig:
    _require(raw.get("model_type") == "audioflamingo3_encoder", "audio_config must be audioflamingo3_encoder")
    _require(raw.get("activation_function", "gelu") == "gelu", "the audio encoder must use exact GELU")
    _require(raw.get("scale_embedding", False) is False, "scaled audio embeddings are not supported")
    config = AudioConfig(
        hidden_size=_positive_int(raw.get("hidden_size", raw.get("d_model", 1280)), "audio hidden size"),
        intermediate_size=_positive_int(raw.get("intermediate_size", raw.get("encoder_ffn_dim", 5120)),
                                        "audio intermediate size"),
        num_layers=_positive_int(raw.get("num_hidden_layers", raw.get("encoder_layers", 32)), "audio layers"),
        num_heads=_positive_int(raw.get("num_attention_heads", raw.get("encoder_attention_heads", 20)),
                                "audio attention heads"),
        num_mel_bins=_positive_int(raw.get("num_mel_bins", 128), "mel bins"),
        max_source_positions=_positive_int(raw.get("max_source_positions", 1500), "audio source positions"),
    )
    _require(config.hidden_size % config.num_heads == 0, "invalid audio attention heads")
    _require(config.max_source_positions % 2 == 0, "audio source positions must be even")
    return config


def _text_config(raw: dict) -> TextConfig:
    _require(raw.get("model_type") == "qwen2", "text_config must be qwen2")
    _require(raw.get("hidden_act", "silu") == "silu", "the text decoder must use SiLU")
    _require(raw.get("use_sliding_window", False) is False, "sliding-window attention is not supported")
    layer_types = raw.get("layer_types")
    layers = _positive_int(raw["num_hidden_layers"], "decoder layers")
    _require(layer_types is None or layer_types == ["full_attention"] * layers,
             "every decoder layer must use full attention")
    rope = raw.get("rope_parameters")
    if rope is None:
        rope = {}
    legacy_rope = raw.get("rope_scaling")
    _require(legacy_rope is None or (
        isinstance(legacy_rope, dict)
        and legacy_rope.get("rope_type", legacy_rope.get("type", "default")) == "default"
    ), "only default RoPE is supported")
    _require(isinstance(rope, dict) and rope.get("rope_type", rope.get("type", "default")) == "default",
             "only default RoPE is supported")
    heads = _positive_int(raw["num_attention_heads"], "decoder attention heads")
    hidden = _positive_int(raw["hidden_size"], "decoder hidden size")
    head_dim = _positive_int(raw.get("head_dim", hidden // heads), "decoder head size")
    _require(head_dim % 2 == 0 and head_dim * heads == hidden, "the decoder head size must divide the hidden size")
    config = TextConfig(
        hidden_size=hidden,
        intermediate_size=_positive_int(raw["intermediate_size"], "decoder intermediate size"),
        num_layers=layers,
        num_heads=heads,
        num_kv_heads=_positive_int(raw.get("num_key_value_heads", heads), "key/value heads"),
        head_dim=head_dim,
        rope_theta=_positive_real(rope.get("rope_theta", raw.get("rope_theta")), "rope_theta"),
        rms_norm_eps=_positive_real(raw["rms_norm_eps"], "rms_norm_eps"),
        vocab_size=_positive_int(raw["vocab_size"], "decoder vocabulary size"),
        max_position_embeddings=_positive_int(raw["max_position_embeddings"], "decoder position capacity"),
    )
    _require(config.num_heads % config.num_kv_heads == 0, "query heads must be a multiple of the key/value heads")
    return config


def load_config(model_dir: Path) -> ModelConfig:
    """Validate the exact checkpoint contract this family implements."""
    raw = _read_json(model_dir / "config.json")
    _require(raw.get("model_type") == "audioflamingo3", "config.json model_type must be audioflamingo3")
    _require(raw.get("architectures") == [ARCHITECTURE], f"only {ARCHITECTURE} is supported")
    require_unquantized(raw)
    _require(raw.get("projector_hidden_act", "gelu") == "gelu", "the projector must use exact GELU")
    _require(raw.get("projector_bias", True) is True, "the projector must have biases")
    text = raw["text_config"]
    _require(text.get("tie_word_embeddings", False) is False and raw.get("tie_word_embeddings", False) is False,
             "the LM head must not be tied to the embedding")
    generation = _read_json(model_dir / "generation_config.json")
    _require(generation.get("do_sample", False) is False, "the checkpoint's generation default must be greedy")
    eos = generation.get("eos_token_id")
    eos_ids = tuple(eos) if isinstance(eos, list) else (eos,)
    text_config = _text_config(text)
    _require(bool(eos_ids) and all(type(i) is int and 0 <= i < text_config.vocab_size for i in eos_ids),
             "invalid eos_token_id")
    audio_id = raw.get("audio_token_id", 151669)
    _require(type(audio_id) is int and 0 <= audio_id < text_config.vocab_size, "invalid audio_token_id")
    return ModelConfig(
        audio=_audio_config(raw["audio_config"]),
        text=text_config,
        audio_token_id=audio_id,
        eos_token_ids=eos_ids,
        max_new_tokens=_positive_int(generation.get("max_new_tokens", 2048), "max_new_tokens"),
    )


def _open_safetensors(model_dir: Path):
    """Open every safetensors shard of the checkpoint with NumPy (BF16 via ml_dtypes)."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        files = sorted(set(_read_json(index_path)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    readers = {}
    for name in files:
        handle = safe_open(str(model_dir / name), framework="numpy")
        for key in handle.keys():
            readers[key] = handle
    _require(bool(readers), "the checkpoint has no safetensors tensors")
    return readers


class Checkpoint:
    """Tensor access by name, as stored (BF16 stays BF16)."""

    def __init__(self, model_dir: Path) -> None:
        self._readers = _open_safetensors(model_dir)

    def names(self) -> list[str]:
        return sorted(self._readers)

    def tensor(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        _require(name in self._readers, f"missing checkpoint tensor {name}")
        value = self._readers[name].get_tensor(name)
        _require(value.dtype in (np.dtype(np.float32), np.dtype(np.float16), BFLOAT16),
                 f"{name} has unsupported dtype {value.dtype}")
        _require(tuple(value.shape) == tuple(shape), f"{name} has shape {value.shape}, expected {shape}")
        return value
