# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and validate LASR CTC checkpoint configuration in one place.

Every field follows the types and defaults of ``LasrCTCConfig``, ``LasrEncoderConfig``,
``LasrFeatureExtractor`` and ``LasrTokenizer``. Values that would not reproduce the reference
graph or decoding are rejected by name before weights are read or an engine is built.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHITECTURE = "LasrForCTC"
MODEL_TYPE = "lasr_ctc"
ENCODER_TYPE = "lasr_encoder"
FEATURE_EXTRACTORS = frozenset({"LasrFeatureExtractor", "LASRFeatureExtractor"})
TOKENIZER_CLASS = "LasrTokenizer"
# PyTorch nn.BatchNorm1d default eps used by LasrEncoderConvolutionModule.
BATCH_NORM_EPS = 1e-5
# Fixed mel band edges in LasrFeatureExtractor.
MEL_LOWER_HZ = 125.0
MEL_UPPER_HZ = 7500.0
# Default engine profile bounds in seconds (60 s covers google/medasr's 43.8 s test clip).
OPT_SECONDS = 15
DEFAULT_MAX_SECONDS = 60
MAX_SECONDS_LIMIT = 600
# Upper bounds enforced before allocating build-time tables or unrolling encoder blocks.
LIMITS = {
    "n_fft": 8192,
    "win_length": 8192,
    "num_hidden_layers": 256,
    "vocab_size": 1 << 20,
    "sampling_rate": 192000,
    "conv_kernel_size": 256,
    "subsampling_conv_kernel_size": 64,
    "subsampling_conv_stride": 16,
    "max_position_embeddings": 100000,
    "head_dim": 2048,
    "num_attention_heads": 256,
    "hidden_size": 65536,
}


@dataclass(frozen=True)
class FrontEnd:
    """Effective LasrFeatureExtractor parameters."""

    sample_rate: int
    n_fft: int
    win_length: int
    hop_length: int
    n_mels: int
    padding_value: float

    @property
    def bins(self) -> int:
        return self.n_fft // 2 + 1

    def mel_frames(self, samples: int) -> int:
        """Unfolded STFT frame count for ``samples`` mono PCM samples (no center padding)."""
        if samples < self.win_length:
            return 0
        return (samples - self.win_length) // self.hop_length + 1


@dataclass(frozen=True)
class Encoder:
    """Effective LasrEncoderConfig parameters."""

    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int
    conv_kernel_size: int
    subsampling_conv_channels: int
    subsampling_conv_kernel_size: int
    subsampling_conv_stride: int
    num_mel_bins: int
    attention_bias: bool
    convolution_bias: bool
    layer_norm_eps: float
    feed_forward_residual_weights: tuple[float, float]
    conv_residual_weights: tuple[float, float]
    rope_theta: float

    @property
    def attention_width(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    def subsampled_frames(self, mel_frames: int) -> int:
        """Frame count after the two Conv1d subsampling layers (kernel k, stride s, padding 0)."""
        length = mel_frames
        k = self.subsampling_conv_kernel_size
        s = self.subsampling_conv_stride
        for _ in range(2):
            if length < k:
                return 0
            length = (length - k) // s + 1
        return length


@dataclass(frozen=True)
class LasrConfig:
    front_end: FrontEnd
    encoder: Encoder
    vocab_size: int
    blank_id: int

    def output_frames(self, samples: int) -> int:
        """CTC frame count for a mono clip of ``samples`` PCM values."""
        return self.encoder.subsampled_frames(self.front_end.mel_frames(samples))


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeats the key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    """Read one JSON object; reject missing files, non-objects and duplicate keys."""
    if not path.is_file():
        raise FileNotFoundError(f"lasr checkpoint is missing {path.name}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"lasr {path.name} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"lasr {path.name} must hold one JSON object")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NotImplementedError(f"lasr does not build this checkpoint: {message}")


def _value(section: dict, key: str, default, where: str, *, nullable: bool = False):
    if key not in section:
        return default
    value = section[key]
    if value is None and not nullable:
        raise ValueError(f"lasr {where}.{key} must not be null")
    return value


def _int(section: dict, key: str, default, where: str, *, minimum: int = 1, nullable: bool = False):
    value = _value(section, key, default, where, nullable=nullable)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"lasr {where}.{key} must be a JSON integer, not {value!r}")
    if value < minimum:
        raise ValueError(f"lasr {where}.{key} must be at least {minimum}, not {value}")
    if value > np.iinfo(np.int32).max:
        raise ValueError(f"lasr {where}.{key} {value} does not fit int32")
    if value > LIMITS.get(key, value):
        raise ValueError(f"lasr builds {where}.{key} up to {LIMITS[key]}, not {value}")
    return value


def _number(section: dict, key: str, default, where: str, *, nullable: bool = False) -> float | None:
    value = _value(section, key, default, where, nullable=nullable)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"lasr {where}.{key} must be a JSON number, not {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    with np.errstate(over="ignore"):
        stored = np.float32(value) if finite else np.float32(np.inf)
    if not finite or not np.isfinite(stored):
        raise ValueError(f"lasr {where}.{key} {value!r} is not a finite float32")
    return float(value)


def _bool(section: dict, key: str, default: bool, where: str) -> bool:
    value = _value(section, key, default, where)
    if not isinstance(value, bool):
        raise ValueError(f"lasr {where}.{key} must be a JSON boolean, not {value!r}")
    return value


def _string(section: dict, key: str, default, where: str) -> str:
    value = _value(section, key, default, where)
    if not isinstance(value, str):
        raise ValueError(f"lasr {where}.{key} must be a JSON string, not {value!r}")
    return value


def _weight_pair(section: dict, key: str, default: tuple[float, float], where: str) -> tuple[float, float]:
    raw = _value(section, key, list(default), where)
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"lasr {where}.{key} must be a two-element list, not {raw!r}")
    first = _number({"v": raw[0]}, "v", None, f"{where}.{key}[0]")
    second = _number({"v": raw[1]}, "v", None, f"{where}.{key}[1]")
    assert first is not None and second is not None
    return (first, second)


def _rope_theta(section: dict, where: str, head_dim: int, max_positions: int) -> float:
    for legacy_key in ("rope_theta", "rope_scaling"):
        if legacy_key in section and section[legacy_key] is not None:
            raise NotImplementedError(
                f"lasr does not build legacy {where}.{legacy_key}; declare rope_parameters instead")
    raw = _value(section, "rope_parameters", None, where, nullable=True)
    if raw is None:
        rope_type = "default"
        theta = 10000.0
    else:
        if not isinstance(raw, dict):
            raise ValueError(f"lasr {where}.rope_parameters must be a JSON object, not {raw!r}")
        rope_type = _string(raw, "rope_type", "default", f"{where}.rope_parameters")
        theta_val = _number(raw, "rope_theta", 10000.0, f"{where}.rope_parameters")
        assert theta_val is not None
        theta = theta_val
    _require(rope_type == "default", f"rope_type {rope_type!r} (only default RoPE is built)")
    theta32 = np.float32(theta)
    if theta <= 0.0 or not np.isfinite(theta32) or float(theta32) <= 0.0:
        raise ValueError(f"lasr {where}.rope_parameters.rope_theta must be a positive float32, not {theta}")
    # Check derived inverse frequencies and maximum angle in FP32, matching LasrEncoderRotaryEmbedding.
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        denom = np.power(theta32, exponents, dtype=np.float32)
        inv_freq = np.where(denom != np.float32(0.0), np.float32(1.0) / denom, np.float32(np.inf))
        max_angles = np.float32(max_positions - 1) * inv_freq
        cos_max = np.cos(max_angles, dtype=np.float32)
        sin_max = np.sin(max_angles, dtype=np.float32)
    if not (np.all(np.isfinite(inv_freq)) and np.all(np.isfinite(max_angles))
            and np.all(np.isfinite(cos_max)) and np.all(np.isfinite(sin_max))):
        raise ValueError(f"lasr {where}.rope_parameters.rope_theta {theta} yields non-finite FP32 RoPE tables")
    return float(theta32)


def _encoder(section: object) -> Encoder:
    where = "encoder_config"
    if not isinstance(section, dict):
        raise ValueError(f"lasr config.json encoder_config must be a JSON object, not {section!r}")
    _require(_string(section, "model_type", ENCODER_TYPE, where) == ENCODER_TYPE,
             f"encoder model_type {section.get('model_type')!r}")
    hidden = _int(section, "hidden_size", 512, where)
    heads = _int(section, "num_attention_heads", 8, where)
    if "num_key_value_heads" in section:
        kv_heads = _int(section, "num_key_value_heads", None, where, nullable=False)
    else:
        kv_heads = heads
    _require(kv_heads == heads,
             f"num_key_value_heads {kv_heads} differs from num_attention_heads {heads} (LasrEncoderConfig forces equal counts)")
    if "head_dim" in section:
        head_dim = _int(section, "head_dim", None, where, nullable=False)
    else:
        _require(hidden % heads == 0, f"hidden_size {hidden} is not divisible by num_attention_heads {heads}")
        head_dim = hidden // heads
    if head_dim > LIMITS["head_dim"]:
        raise ValueError(f"lasr builds {where}.head_dim up to {LIMITS['head_dim']}, not {head_dim}")
    _require(head_dim >= 2 and head_dim % 2 == 0, f"head_dim {head_dim} must be even for RoPE")
    _require(_string(section, "hidden_act", "silu", where) == "silu",
             f"hidden_act {section.get('hidden_act')!r} (only silu is built)")
    layers = _int(section, "num_hidden_layers", 17, where)
    intermediate = _int(section, "intermediate_size", 2048, where)
    max_positions = _int(section, "max_position_embeddings", 10000, where)
    conv_kernel = _int(section, "conv_kernel_size", 32, where)
    sub_channels = _int(section, "subsampling_conv_channels", 256, where)
    sub_kernel = _int(section, "subsampling_conv_kernel_size", 5, where)
    sub_stride = _int(section, "subsampling_conv_stride", 2, where)
    num_mel_bins = _int(section, "num_mel_bins", 128, where)
    attn_bias = _bool(section, "attention_bias", False, where)
    conv_bias = _bool(section, "convolution_bias", False, where)
    ln_eps = _number(section, "layer_norm_eps", 1e-6, where)
    assert ln_eps is not None
    ln_eps32 = float(np.float32(ln_eps))
    if ln_eps <= 0.0 or ln_eps32 <= 0.0:
        raise ValueError(f"lasr {where}.layer_norm_eps must remain positive in float32, not {ln_eps}")
    bn_mom = _number(section, "batch_norm_momentum", 0.01, where, nullable=True)
    if bn_mom is not None and not 0.0 <= bn_mom <= 1.0:
        raise ValueError(f"lasr {where}.batch_norm_momentum {bn_mom} is outside [0, 1]")
    for key in ("dropout", "dropout_positions", "layerdrop", "activation_dropout", "attention_dropout"):
        p = _number(section, key, 0.0, where)
        assert p is not None
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"lasr {where}.{key} {p} is outside [0, 1]")
    _number(section, "initializer_range", 0.02, where)
    ff_weights = _weight_pair(section, "feed_forward_residual_weights", (1.5, 0.5), where)
    conv_weights = _weight_pair(section, "conv_residual_weights", (2.0, 1.0), where)
    rope_theta = _rope_theta(section, where, head_dim, max_positions)
    return Encoder(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_layers=layers,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=max_positions,
        conv_kernel_size=conv_kernel,
        subsampling_conv_channels=sub_channels,
        subsampling_conv_kernel_size=sub_kernel,
        subsampling_conv_stride=sub_stride,
        num_mel_bins=num_mel_bins,
        attention_bias=attn_bias,
        convolution_bias=conv_bias,
        layer_norm_eps=ln_eps,
        feed_forward_residual_weights=ff_weights,
        conv_residual_weights=conv_weights,
        rope_theta=rope_theta,
    )


def _parse_front_end(section: dict, where: str) -> FrontEnd:
    fe_type = _string(section, "feature_extractor_type", "LasrFeatureExtractor", where)
    _require(fe_type in FEATURE_EXTRACTORS, f"feature_extractor_type {fe_type!r}")
    sample_rate = _int(section, "sampling_rate", 16000, where)
    n_fft = _int(section, "n_fft", 512, where)
    win_length = _int(section, "win_length", 400, where, minimum=2)
    hop_length = _int(section, "hop_length", 160, where)
    n_mels = _int(section, "feature_size", 128, where)
    padding_value = _number(section, "padding_value", 0.0, where)
    assert padding_value is not None
    _require(n_fft % 2 == 0, f"odd n_fft {n_fft}")
    _require(win_length <= n_fft, f"win_length {win_length} above n_fft {n_fft}")
    _require(sample_rate == 16000, f"sampling_rate {sample_rate} (only 16000 Hz is supported)")
    _require(n_mels <= n_fft // 2, f"{n_mels} mel bins over {n_fft // 2} non-DC spectrogram bins")
    return FrontEnd(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        padding_value=padding_value,
    )


def _front_end(model_dir: Path) -> FrontEnd:
    proc_path = model_dir / "processor_config.json"
    pre_path = model_dir / "preprocessor_config.json"
    if not proc_path.is_file() and not pre_path.is_file():
        raise FileNotFoundError(f"lasr checkpoint is missing processor_config.json and preprocessor_config.json: {model_dir}")
    front: FrontEnd | None = None
    if proc_path.is_file():
        processor = read_json(proc_path)
        section = processor.get("feature_extractor")
        if not isinstance(section, dict):
            raise ValueError(f"lasr processor_config.json needs a feature_extractor object, not {section!r}")
        front = _parse_front_end(section, "processor_config.feature_extractor")
    if pre_path.is_file():
        pre_front = _parse_front_end(read_json(pre_path), "preprocessor_config")
        if front is not None and pre_front != front:
            raise ValueError(
                f"lasr processor_config.json ({front}) and preprocessor_config.json ({pre_front}) disagree")
        front = pre_front
    assert front is not None
    return front


def _blank_id(top: dict, model_dir: Path, pieces: dict[str, int], vocab_size: int) -> int:
    from .vocabulary import effective_pad_token

    pad = _int(top, "pad_token_id", 0, "config", minimum=0, nullable=True)
    _require(pad is not None, "pad_token_id null (it is the CTC blank)")
    _require(pad < vocab_size, f"pad_token_id {pad} outside vocab_size {vocab_size}")
    ctc_tokens = {token for token, token_id in pieces.items() if 0 <= token_id < vocab_size}
    token = effective_pad_token(model_dir, ctc_tokens)
    if token is None:
        raise ValueError("lasr tokenizer_config.pad_token must not be null")
    _require(token in pieces, f"tokenizer pad_token {token!r} is missing from tokenizer.json")
    _require(pieces[token] == pad,
             f"tokenizer pad_token id {pieces[token]} differs from config pad_token_id {pad}")
    return pad


def tokenizer_settings(model_dir: Path) -> dict:
    """Read tokenizer_config.json, merging legacy special_tokens_map.json when no added_tokens_decoder exists."""
    settings = read_json(Path(model_dir) / "tokenizer_config.json")
    legacy = Path(model_dir) / "special_tokens_map.json"
    if "added_tokens_decoder" not in settings and legacy.is_file():
        settings = {**settings, **read_json(legacy)}
    return settings


def resolve(model_dir: Path, pieces: dict[str, int] | None = None) -> LasrConfig:
    """Read and validate config.json, processor/preprocessor configs and tokenizer settings."""
    model_dir = Path(model_dir)
    top = read_json(model_dir / "config.json")
    _require(top.get("model_type") == MODEL_TYPE, f"model_type {top.get('model_type')!r}")
    if "architectures" in top:
        _require(top.get("architectures") == [ARCHITECTURE], f"architectures {top.get('architectures')!r}")
    raw_encoder = _value(top, "encoder_config", None, "config", nullable=True)
    encoder = _encoder({} if raw_encoder is None else raw_encoder)
    vocab = _int(top, "vocab_size", 512, "config")
    front = _front_end(model_dir)
    _require(front.n_mels == encoder.num_mel_bins,
             f"{front.n_mels} feature-extractor mel bins for an encoder of {encoder.num_mel_bins}")
    tokenizer_config = read_json(model_dir / "tokenizer_config.json")
    _require(tokenizer_config.get("tokenizer_class") == TOKENIZER_CLASS,
             f"tokenizer_class {tokenizer_config.get('tokenizer_class')!r}")
    settings = tokenizer_settings(model_dir)
    _require(not _bool(settings, "clean_up_tokenization_spaces", False, "tokenizer settings"),
             "clean_up_tokenization_spaces true (the runtime decodes without clean-up)")
    if pieces is None:
        from .vocabulary import read_pieces

        pieces = read_pieces(model_dir)
    blank = _blank_id(top, model_dir, pieces, vocab)
    cfg = LasrConfig(front_end=front, encoder=encoder, vocab_size=vocab, blank_id=blank)
    _check_static_tensor_volumes(cfg)
    return cfg


def _check_static_tensor_volumes(cfg: LasrConfig) -> None:
    """Reject checkpoints whose static weights or bias-folded constants exceed int32 element counts."""
    e = cfg.encoder
    int32_max = int(np.iinfo(np.int32).max)
    fold_pad = 8
    volumes = {
        "subsampler.conv_0.weight": e.hidden_size * e.hidden_size * e.subsampling_conv_kernel_size,
        "subsampler.conv_1.weight": e.subsampling_conv_channels * e.hidden_size * e.subsampling_conv_kernel_size,
        "subsampler.dense_0.weight": e.hidden_size * (e.num_mel_bins + fold_pad),
        "subsampler.dense_1.weight": e.hidden_size * (e.subsampling_conv_channels + fold_pad),
        "feed_forward.linear": e.intermediate_size * (e.hidden_size + fold_pad),
        "feed_forward.out": e.hidden_size * (e.intermediate_size + fold_pad),
        "self_attn.proj": e.num_heads * e.head_dim * (e.hidden_size + fold_pad),
        "self_attn.out": e.hidden_size * (e.num_heads * e.head_dim + fold_pad),
        "conv.pointwise": 2 * e.hidden_size * (e.hidden_size + fold_pad),
        "ctc_head.weight": cfg.vocab_size * (e.hidden_size + fold_pad),
    }
    for name, elements in volumes.items():
        if elements > int32_max:
            raise ValueError(f"lasr static tensor {name} has {elements} elements, above int32 limit {int32_max}")


MAX_ATTENTION_SCORES = 256_000_000


def _max_samples_for_frames(cfg: LasrConfig, max_frames: int) -> int:
    """Largest sample count whose subsampled output length stays within max_frames."""
    e = cfg.encoder
    fe = cfg.front_end
    k = e.subsampling_conv_kernel_size
    s = e.subsampling_conv_stride
    t1 = max_frames * s + k - 1
    mel = t1 * s + k - 1
    return fe.win_length + mel * fe.hop_length - 1


def sample_limits(cfg: LasrConfig, max_samples: int | None = None) -> dict[str, int]:
    """Accepted mono clip lengths in samples and the engine's waveform profile."""
    import math

    fe = cfg.front_end
    e = cfg.encoder
    k = e.subsampling_conv_kernel_size
    s = e.subsampling_conv_stride
    min_mel = (k - 1) * s + k
    min_samples = fe.win_length + (min_mel - 1) * fe.hop_length
    while cfg.output_frames(min_samples) < 1:
        min_samples += 1
    int32_max = int(np.iinfo(np.int32).max)
    int32_cap = int32_max // 2
    # Bias-folded linear layers append 8 aligned columns (graph._FOLD) to rank-2 inputs.
    fold_pad = 8
    max_out_width = max(
        2 * e.hidden_size,
        e.hidden_size + fold_pad,
        e.intermediate_size + fold_pad,
        cfg.vocab_size,
        e.num_heads * e.head_dim + fold_pad,
        e.subsampling_conv_channels + fold_pad,
    )
    max_frames_volume = min(
        e.max_position_embeddings,
        math.isqrt(MAX_ATTENTION_SCORES // e.num_heads),
        int32_max // max_out_width,
    )
    # Front-end produces [mel_frames, win_length], [mel_frames, 2 * bins] (= n_fft + 2),
    # [mel_frames, n_mels] (and +fold_pad for dense_0 bias folding), and dense_0 outputs [mel_frames, hidden_size].
    max_mel_width = max(fe.win_length, 2 * fe.bins, fe.n_mels + fold_pad, e.hidden_size)
    max_mel_frames = int32_max // max_mel_width
    max_samples_mel = fe.win_length + max_mel_frames * fe.hop_length - 1
    limit = min(
        MAX_SECONDS_LIMIT * fe.sample_rate,
        _max_samples_for_frames(cfg, max_frames_volume),
        max_samples_mel,
        int32_cap,
    )
    if limit < min_samples:
        raise ValueError(
            f"lasr profile limits (max_position_embeddings={e.max_position_embeddings}, "
            f"num_heads={e.num_heads}) cannot hold even one CTC frame")
    if max_samples is None:
        max_samples = min(DEFAULT_MAX_SECONDS * fe.sample_rate, limit)
    if not isinstance(max_samples, int) or isinstance(max_samples, bool):
        raise ValueError(f"lasr max_sequence_length must be an integer sample count, not {max_samples!r}")
    if not min_samples <= max_samples <= limit:
        raise ValueError(
            f"lasr max_sequence_length is the longest clip in samples: {min_samples} to {limit}, not {max_samples}")
    opt_samples = min(max(OPT_SECONDS * fe.sample_rate, min_samples), max_samples)
    max_output_frames = cfg.output_frames(max_samples)
    if max_output_frames > e.max_position_embeddings:
        raise ValueError(
            f"lasr max_sequence_length {max_samples} produces {max_output_frames} frames, "
            f"above max_position_embeddings {e.max_position_embeddings}")
    attn_scores = e.num_heads * max_output_frames * max_output_frames
    if attn_scores > MAX_ATTENTION_SCORES:
        raise ValueError(
            f"lasr max_sequence_length {max_samples} produces {attn_scores} attention scores per layer, "
            f"above limit {MAX_ATTENTION_SCORES}")
    return {
        "min_samples": min_samples,
        "opt_samples": opt_samples,
        "max_samples": max_samples,
        "max_output_frames": max_output_frames,
    }
