# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CogVideoX checkpoint layout: strict configuration and safetensors validation."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

_DTYPES = {"BF16": ml_dtypes.bfloat16, "F16": np.float16, "F32": np.float32}


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"CogVideoX checkpoint is missing {path}")
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _require_eq(config: dict, key: str, expected, where: str) -> None:
    if key not in config or config[key] != expected:
        raise ValueError(
            f"{where}: {key}={config.get(key)!r} is not supported (expected {expected!r})"
        )


def _require_int(
    config: dict,
    key: str,
    where: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in config:
        raise ValueError(f"{where}: missing required integer key {key!r}")
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: {key}={value!r} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where}: {key}={value} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{where}: {key}={value} must be <= {maximum}")
    return value


def _require_float(
    config: dict,
    key: str,
    where: str,
    *,
    strictly_positive: bool = False,
    maximum: float | None = None,
) -> float:
    if key not in config:
        raise ValueError(f"{where}: missing required numeric key {key!r}")
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: {key}={value!r} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{where}: {key}={value!r} must be finite")
    if strictly_positive and result <= 0.0:
        raise ValueError(f"{where}: {key}={result} must be positive")
    if maximum is not None and result > maximum:
        raise ValueError(f"{where}: {key}={result} must be <= {maximum}")
    return result


def _require_fp32_positive(config: dict, key: str, where: str) -> float:
    result = _require_float(config, key, where, strictly_positive=True)
    if result < float(np.finfo(np.float32).tiny) or result > float(np.finfo(np.float32).max):
        raise ValueError(f"{where}: {key}={result} must be normal and positive in float32")
    return result


def _require_bool(config: dict, key: str, expected: bool, where: str) -> None:
    if key not in config or not isinstance(config[key], bool) or config[key] != expected:
        raise ValueError(
            f"{where}: {key}={config.get(key)!r} is not supported (expected {expected!r})"
        )


@dataclass(frozen=True)
class TransformerConfig:
    num_layers: int
    num_heads: int
    head_dim: int
    in_channels: int
    out_channels: int
    time_embed_dim: int
    text_embed_dim: int
    max_text_seq_length: int
    patch_size: int
    sample_height: int
    sample_width: int
    sample_frames: int
    temporal_compression_ratio: int
    spatial_interpolation_scale: float
    temporal_interpolation_scale: float
    norm_eps: float
    attention_bias: bool
    patch_bias: bool

    @property
    def inner_dim(self) -> int:
        return self.num_heads * self.head_dim


@dataclass(frozen=True)
class TextEncoderConfig:
    d_model: int
    d_kv: int
    d_ff: int
    num_heads: int
    num_layers: int
    vocab_size: int
    num_buckets: int
    max_distance: int
    eps: float


@dataclass(frozen=True)
class VaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    groups: int
    eps: float
    temporal_compression_ratio: int
    scaling_factor: float

    @property
    def spatial_scale_factor(self) -> int:
        return 2 ** (len(self.block_out_channels) - 1)


@dataclass(frozen=True)
class SchedulerConfig:
    num_train_timesteps: int
    beta_start: float
    beta_end: float
    snr_shift_scale: float


@dataclass(frozen=True)
class CogVideoCheckpoint:
    root: Path
    transformer: TransformerConfig
    text_encoder: TextEncoderConfig
    vae: VaeConfig
    scheduler: SchedulerConfig


def load_checkpoint(root: Path) -> CogVideoCheckpoint:
    """Read and strictly validate every configuration file the family consumes."""
    root = Path(root)
    index = _read_json(root / "model_index.json")
    _require_eq(index, "_class_name", "CogVideoXPipeline", "model_index.json")
    for component, expected in (
        ("transformer", ["diffusers", "CogVideoXTransformer3DModel"]),
        ("text_encoder", ["transformers", "T5EncoderModel"]),
        ("vae", ["diffusers", "AutoencoderKLCogVideoX"]),
        ("scheduler", ["diffusers", "CogVideoXDDIMScheduler"]),
    ):
        _require_eq(index, component, expected, "model_index.json")
    tokenizer_entry = index.get("tokenizer")
    if (
        not isinstance(tokenizer_entry, list)
        or len(tokenizer_entry) != 2
        or tokenizer_entry[0] != "transformers"
        or tokenizer_entry[1] not in ("T5Tokenizer", "T5TokenizerFast")
    ):
        raise ValueError(
            f"model_index.json: unsupported tokenizer {tokenizer_entry!r}; "
            "expected transformers T5Tokenizer or T5TokenizerFast"
        )

    t = _read_json(root / "transformer" / "config.json")
    _require_eq(t, "_class_name", "CogVideoXTransformer3DModel", "transformer")
    _require_eq(t, "activation_fn", "gelu-approximate", "transformer")
    _require_eq(t, "timestep_activation_fn", "silu", "transformer")
    _require_bool(t, "flip_sin_to_cos", True, "transformer")
    if _require_int(t, "freq_shift", "transformer") != 0:
        raise ValueError("transformer: only freq_shift=0 is supported")
    _require_bool(t, "norm_elementwise_affine", True, "transformer")
    if t.get("patch_size_t") is not None:
        raise ValueError("transformer: CogVideoX-1.5 patch_size_t is not supported")
    if t.get("ofs_embed_dim") is not None:
        raise ValueError("transformer: ofs_embed_dim is not supported")
    if t.get("use_rotary_positional_embeddings", False) is not False:
        raise ValueError("transformer: rotary positional embeddings are not supported")
    if t.get("use_learned_positional_embeddings", False) is not False:
        raise ValueError("transformer: learned positional embeddings are not supported")
    attention_bias = t.get("attention_bias", True)
    if not isinstance(attention_bias, bool):
        raise ValueError(f"transformer: attention_bias={attention_bias!r} must be a bool")
    patch_bias = t.get("patch_bias", True)
    if not isinstance(patch_bias, bool):
        raise ValueError(f"transformer: patch_bias={patch_bias!r} must be a bool")

    in_channels = _require_int(t, "in_channels", "transformer", minimum=1, maximum=1024)
    out_channels = (
        _require_int(t, "out_channels", "transformer", minimum=1, maximum=1024)
        if "out_channels" in t
        else 16
    )
    if out_channels != in_channels:
        raise ValueError(
            f"transformer: out_channels ({out_channels}) must equal in_channels ({in_channels})"
        )
    num_heads = _require_int(t, "num_attention_heads", "transformer", minimum=1, maximum=4096)
    head_dim = _require_int(t, "attention_head_dim", "transformer", minimum=1, maximum=4096)
    inner_dim = num_heads * head_dim
    if inner_dim % 16 != 0 or inner_dim > 65536:
        raise ValueError(
            f"transformer: inner_dim ({inner_dim}) must be a multiple of 16 in [16, 65536]"
        )
    patch_size = _require_int(t, "patch_size", "transformer", minimum=1, maximum=64)
    transformer = TransformerConfig(
        num_layers=_require_int(t, "num_layers", "transformer", minimum=1, maximum=256),
        num_heads=num_heads,
        head_dim=head_dim,
        in_channels=in_channels,
        out_channels=out_channels,
        time_embed_dim=_require_int(t, "time_embed_dim", "transformer", minimum=1, maximum=65536),
        text_embed_dim=_require_int(t, "text_embed_dim", "transformer", minimum=1, maximum=65536),
        max_text_seq_length=_require_int(
            t, "max_text_seq_length", "transformer", minimum=1, maximum=4096
        ),
        patch_size=patch_size,
        sample_height=_require_int(t, "sample_height", "transformer", minimum=patch_size, maximum=1024),
        sample_width=_require_int(t, "sample_width", "transformer", minimum=patch_size, maximum=1024),
        sample_frames=_require_int(t, "sample_frames", "transformer", minimum=1, maximum=129),
        temporal_compression_ratio=_require_int(
            t, "temporal_compression_ratio", "transformer", minimum=1, maximum=32
        ),
        spatial_interpolation_scale=_require_float(
            t, "spatial_interpolation_scale", "transformer", strictly_positive=True
        ),
        temporal_interpolation_scale=_require_float(
            t, "temporal_interpolation_scale", "transformer", strictly_positive=True
        ),
        norm_eps=_require_fp32_positive(t, "norm_eps", "transformer"),
        attention_bias=attention_bias,
        patch_bias=patch_bias,
    )

    e = _read_json(root / "text_encoder" / "config.json")
    _require_eq(e, "model_type", "t5", "text_encoder")
    _require_eq(e, "feed_forward_proj", "gated-gelu", "text_encoder")
    _require_eq(e, "dense_act_fn", "gelu_new", "text_encoder")
    if "is_gated_act" in e:
        _require_bool(e, "is_gated_act", True, "text_encoder")
    num_buckets = _require_int(e, "relative_attention_num_buckets", "text_encoder", minimum=4)
    if num_buckets % 4 != 0:
        raise ValueError(
            f"text_encoder: relative_attention_num_buckets ({num_buckets}) must be a multiple of 4"
        )
    max_distance = _require_int(e, "relative_attention_max_distance", "text_encoder", minimum=2)
    if max_distance <= num_buckets // 4:
        raise ValueError(
            f"text_encoder: relative_attention_max_distance ({max_distance}) must exceed {num_buckets // 4}"
        )
    text_encoder = TextEncoderConfig(
        d_model=_require_int(e, "d_model", "text_encoder", minimum=1, maximum=65536),
        d_kv=_require_int(e, "d_kv", "text_encoder", minimum=1, maximum=4096),
        d_ff=_require_int(e, "d_ff", "text_encoder", minimum=1, maximum=262144),
        num_heads=_require_int(e, "num_heads", "text_encoder", minimum=1, maximum=4096),
        num_layers=_require_int(e, "num_layers", "text_encoder", minimum=1, maximum=256),
        vocab_size=_require_int(e, "vocab_size", "text_encoder", minimum=3, maximum=1000000),
        num_buckets=num_buckets,
        max_distance=max_distance,
        eps=_require_fp32_positive(e, "layer_norm_epsilon", "text_encoder"),
    )
    if text_encoder.d_model != transformer.text_embed_dim:
        raise ValueError(
            f"text_encoder d_model ({text_encoder.d_model}) must equal "
            f"transformer text_embed_dim ({transformer.text_embed_dim})"
        )

    v = _read_json(root / "vae" / "config.json")
    _require_eq(v, "_class_name", "AutoencoderKLCogVideoX", "vae")
    _require_eq(v, "act_fn", "silu", "vae")
    if v.get("use_post_quant_conv", False) is not False:
        raise ValueError("vae: use_post_quant_conv=True is not supported")
    if v.get("invert_scale_latents", False) is not False:
        raise ValueError("vae: invert_scale_latents=True is not supported")
    if v.get("shift_factor") is not None:
        raise ValueError("vae: shift_factor is not supported")
    if v.get("latents_mean") is not None or v.get("latents_std") is not None:
        raise ValueError("vae: per-channel latent statistics are not supported")
    raw_channels = v.get("block_out_channels")
    if (
        not isinstance(raw_channels, list)
        or len(raw_channels) < 2
        or len(raw_channels) > 7
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in raw_channels)
    ):
        raise ValueError(f"vae: invalid block_out_channels {raw_channels!r}")
    block_out_channels = tuple(raw_channels)
    up_block_types = v.get("up_block_types")
    if (
        not isinstance(up_block_types, list)
        or len(up_block_types) != len(block_out_channels)
        or any(kind != "CogVideoXUpBlock3D" for kind in up_block_types)
    ):
        raise ValueError(f"vae: unsupported up_block_types {up_block_types!r}")
    groups = _require_int(v, "norm_num_groups", "vae", minimum=1)
    for channels in block_out_channels:
        if channels % groups != 0:
            raise ValueError(f"vae: channel count {channels} is not divisible by norm_num_groups={groups}")
    temporal_ratio = _require_int(v, "temporal_compression_ratio", "vae", minimum=1, maximum=32)
    if temporal_ratio & (temporal_ratio - 1) != 0:
        raise ValueError(f"vae: temporal_compression_ratio ({temporal_ratio}) must be a power of 2")
    temporal_levels = temporal_ratio.bit_length() - 1
    if temporal_levels > len(block_out_channels) - 1:
        raise ValueError("vae: temporal_compression_ratio exceeds upsampling stages")
    if temporal_ratio != transformer.temporal_compression_ratio:
        raise ValueError(
            f"vae temporal_compression_ratio ({temporal_ratio}) must match "
            f"transformer ({transformer.temporal_compression_ratio})"
        )
    layers_per_block = _require_int(v, "layers_per_block", "vae", minimum=1, maximum=16)
    cache_count = 6 + 2 * len(block_out_channels) * (layers_per_block + 1)
    if cache_count > 256:
        raise ValueError(f"vae: causal conv cache count ({cache_count}) exceeds runtime limit 256")
    vae = VaeConfig(
        in_channels=_require_int(v, "in_channels", "vae", minimum=1),
        out_channels=_require_int(v, "out_channels", "vae", minimum=1),
        latent_channels=_require_int(v, "latent_channels", "vae", minimum=1, maximum=1024),
        block_out_channels=block_out_channels,
        layers_per_block=layers_per_block,
        groups=groups,
        eps=_require_fp32_positive(v, "norm_eps", "vae"),
        temporal_compression_ratio=temporal_ratio,
        scaling_factor=_require_float(
            v, "scaling_factor", "vae", strictly_positive=True, maximum=1e6
        ),
    )
    inv_scale = 1.0 / vae.scaling_factor
    if not math.isfinite(inv_scale) or inv_scale <= 0.0 or inv_scale > float(np.finfo(np.float32).max):
        raise ValueError(
            f"vae: 1/scaling_factor ({vae.scaling_factor}) is not finite and positive in float32"
        )
    if vae.out_channels != 3:
        raise ValueError(f"vae: out_channels must be 3 (RGB), got {vae.out_channels}")
    if vae.latent_channels != transformer.in_channels:
        raise ValueError(
            f"vae latent_channels ({vae.latent_channels}) must match "
            f"transformer in_channels ({transformer.in_channels})"
        )

    s = _read_json(root / "scheduler" / "scheduler_config.json")
    _require_eq(s, "_class_name", "CogVideoXDDIMScheduler", "scheduler")
    _require_eq(s, "beta_schedule", "scaled_linear", "scheduler")
    _require_eq(s, "prediction_type", "v_prediction", "scheduler")
    _require_eq(s, "timestep_spacing", "trailing", "scheduler")
    _require_bool(s, "clip_sample", False, "scheduler")
    _require_bool(s, "set_alpha_to_one", True, "scheduler")
    _require_bool(s, "rescale_betas_zero_snr", True, "scheduler")
    if s.get("trained_betas") is not None:
        raise ValueError("scheduler: trained_betas is not supported")
    if _require_int(s, "steps_offset", "scheduler") != 0:
        raise ValueError("scheduler: only steps_offset=0 is supported")
    beta_start = _require_float(s, "beta_start", "scheduler", strictly_positive=True)
    beta_end = _require_float(s, "beta_end", "scheduler", strictly_positive=True)
    if not (0.0 < beta_start < beta_end < 1.0):
        raise ValueError(
            f"scheduler: expected 0 < beta_start ({beta_start}) < beta_end ({beta_end}) < 1"
        )
    scheduler = SchedulerConfig(
        num_train_timesteps=_require_int(
            s, "num_train_timesteps", "scheduler", minimum=50, maximum=10000
        ),
        beta_start=beta_start,
        beta_end=beta_end,
        snr_shift_scale=_require_float(
            s, "snr_shift_scale", "scheduler", strictly_positive=True, maximum=1e6
        ),
    )
    # Mirror CogVideoXDDIMScheduler (runtime/scheduler.cpp): scaled-linear betas, SNR shift,
    # then zero-terminal-SNR rescaling, ensuring sqrt(alpha_0) > sqrt(alpha_T) in float64.
    s0 = math.sqrt(scheduler.beta_start)
    s1 = math.sqrt(scheduler.beta_end)
    n_ts = scheduler.num_train_timesteps
    shift = scheduler.snr_shift_scale
    prod = 1.0
    shifted_vals: list[float] = []
    for i in range(n_ts):
        b_sqrt = s1 if i + 1 == n_ts else s0 + (s1 - s0) * (i / (n_ts - 1))
        prod *= 1.0 - b_sqrt * b_sqrt
        denom = shift + (1.0 - shift) * prod
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError("scheduler: degenerate snr_shift_scale denominator")
        shifted = prod / denom
        if not math.isfinite(shifted) or shifted < 0.0:
            raise ValueError("scheduler: degenerate shifted alpha_cumprod")
        shifted_vals.append(shifted)
    sqrt_0 = math.sqrt(shifted_vals[0])
    sqrt_t = math.sqrt(shifted_vals[-1])
    if not (math.isfinite(sqrt_0) and math.isfinite(sqrt_t) and sqrt_0 > sqrt_t):
        raise ValueError(
            "scheduler: degenerate beta_start/beta_end/snr_shift_scale schedule "
            "(shifted cumulative alphas collapse)"
        )
    scale = sqrt_0 / (sqrt_0 - sqrt_t)
    for i in range(n_ts - 1):
        rescaled_sqrt = (math.sqrt(shifted_vals[i]) - sqrt_t) * scale
        a_cum = rescaled_sqrt * rescaled_sqrt
        if not (math.isfinite(a_cum) and 0.0 < a_cum < 1.0 and (1.0 - a_cum) > 0.0):
            raise ValueError(
                "scheduler: degenerate rescaled alpha_cumprod (beta_prod_t collapses)"
            )

    return CogVideoCheckpoint(root, transformer, text_encoder, vae, scheduler)


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safetensors format header limit


class SafetensorsDirectory:
    """Lazy, memory-mapped access to one component's safetensors with header validation."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        files = sorted(self.directory.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors files in {self.directory}")
        self._index: dict[str, tuple[Path, int, dict]] = {}
        for path in files:
            file_size = path.stat().st_size
            with path.open("rb") as handle:
                prefix = handle.read(8)
                if len(prefix) != 8:
                    raise ValueError(f"truncated safetensors header in {path}")
                (length,) = struct.unpack("<Q", prefix)
                if length > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(
                        f"safetensors header length ({length}) exceeds 100 MiB limit in {path}"
                    )
                if 8 + length > file_size:
                    raise ValueError(f"safetensors header length exceeds file size in {path}")
                header = json.loads(
                    handle.read(length), object_pairs_hook=_no_duplicate_keys
                )
            if not isinstance(header, dict):
                raise ValueError(f"safetensors header must be a JSON object in {path}")
            header.pop("__metadata__", None)
            data_base = 8 + length
            data_size = file_size - data_base
            shard_entries: list[tuple[int, int, str, dict]] = []
            for name, entry in header.items():
                if not isinstance(entry, dict):
                    raise ValueError(f"{name}: invalid safetensors entry in {path}")
                if name in self._index:
                    raise ValueError(f"tensor {name} appears in more than one shard")
                dtype_name = entry.get("dtype")
                if dtype_name not in _DTYPES:
                    raise ValueError(f"{name}: unsupported stored dtype {dtype_name!r}")
                shape = entry.get("shape")
                if (
                    not isinstance(shape, list)
                    or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape)
                ):
                    raise ValueError(f"{name}: invalid safetensors shape {shape!r}")
                offsets = entry.get("data_offsets")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
                    or offsets[0] < 0
                    or offsets[1] < offsets[0]
                    or data_base + offsets[1] > file_size
                ):
                    raise ValueError(f"{name}: invalid safetensors data_offsets {offsets!r}")
                expected_bytes = math.prod(shape) * np.dtype(_DTYPES[dtype_name]).itemsize
                if offsets[1] - offsets[0] != expected_bytes:
                    raise ValueError(
                        f"{name}: safetensors byte span ({offsets[1] - offsets[0]}) "
                        f"disagrees with shape {shape} and dtype {dtype_name} ({expected_bytes})"
                    )
                shard_entries.append((offsets[0], offsets[1], name, entry))
            # Safetensors requires non-overlapping spans that cover the data buffer contiguously.
            shard_entries.sort(key=lambda item: (item[0], item[1]))
            cursor = 0
            for start, end, name, _ in shard_entries:
                if start < cursor:
                    raise ValueError(
                        f"{name}: overlapping safetensors span [{start}, {end}) in {path}"
                    )
                if start > cursor:
                    raise ValueError(
                        f"{name}: uncovered safetensors gap [{cursor}, {start}) in {path}"
                    )
                cursor = end
            if cursor != data_size:
                raise ValueError(
                    f"safetensors data spans end at {cursor}, expected {data_size} in {path}"
                )
            for _, _, name, entry in shard_entries:
                self._index[name] = (path, data_base, entry)
        self._maps: dict[Path, np.memmap] = {}

    def names(self) -> set[str]:
        return set(self._index)

    def close(self) -> None:
        self._maps.clear()

    def shape(self, name: str) -> tuple[int, ...]:
        if name not in self._index:
            raise KeyError(f"{self.directory.name}: missing tensor {name}")
        return tuple(self._index[name][2]["shape"])

    def dtype(self, name: str) -> str:
        if name not in self._index:
            raise KeyError(f"{self.directory.name}: missing tensor {name}")
        return str(self._index[name][2]["dtype"])

    def require_tensors(self, expected: dict[str, tuple[int, ...]]) -> None:
        """Validate every required tensor's presence, supported dtype, and exact shape from headers."""
        for name, expected_shape in expected.items():
            if name not in self._index:
                raise KeyError(f"{self.directory.name}: missing required tensor {name}")
            actual_shape = self.shape(name)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"{self.directory.name}: tensor {name} has shape {actual_shape}, "
                    f"expected {expected_shape}"
                )

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._index:
            raise KeyError(f"{self.directory.name}: missing tensor {name}")
        path, offset, entry = self._index[name]
        dtype = _DTYPES[entry["dtype"]]
        mapped = self._maps.get(path)
        if mapped is None:
            mapped = np.memmap(path, dtype=np.uint8, mode="r")
            self._maps[path] = mapped
        begin, end = entry["data_offsets"]
        raw = mapped[offset + begin : offset + end]
        return np.frombuffer(raw, dtype=dtype).reshape(entry["shape"])
