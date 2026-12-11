# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and weights for the Mochi 1 Preview Diffusers checkpoint."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

_DTYPES = {"BF16": ml_dtypes.bfloat16, "F16": np.float16, "F32": np.float32}

CHANNELS = 12
SPATIAL_RATIO = 8
TEMPORAL_RATIO = 6
PATCH = 2
TEXT_LENGTH = 256


@dataclass(frozen=True)
class Profile:
    height: int
    width: int
    frames: int

    def __post_init__(self) -> None:
        multiple = SPATIAL_RATIO * PATCH
        for side in (self.height, self.width):
            if type(side) is not int or not 64 <= side <= 848 or side % multiple:
                raise ValueError(
                    f"Mochi height and width must be multiples of {multiple} in [64, 848]"
                )
        if (
            type(self.frames) is not int
            or not 1 <= self.frames <= 85
            or (self.frames - 1) % TEMPORAL_RATIO
        ):
            raise ValueError("Mochi frame count must be 6k+1 in [1, 85]")
        if math.prod(self.latent_shape[2:]) // PATCH**2 > 25000:
            raise ValueError("Mochi profile exceeds 25,000 joint-attention image tokens")

    @property
    def latent_shape(self) -> tuple[int, int, int, int, int]:
        return (
            1,
            CHANNELS,
            (self.frames - 1) // TEMPORAL_RATIO + 1,
            self.height // SPATIAL_RATIO,
            self.width // SPATIAL_RATIO,
        )


@dataclass(frozen=True)
class TextEncoderConfig:
    d_model: int = 4096
    d_kv: int = 64
    d_ff: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    vocab_size: int = 32128
    num_buckets: int = 32
    max_distance: int = 128
    eps: float = 1e-6


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle, object_pairs_hook=_no_duplicate_keys)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return data


def weight_files(directory: Path, stem: str, variant: str | None = None) -> list[Path]:
    """Resolve the selected variant, including the Diffusers variant index naming."""
    basename = f"{stem}.safetensors"
    index = directory / (
        f"{basename}.index.{variant}.json" if variant else f"{basename}.index.json"
    )
    if index.is_file():
        weight_map = _read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid weight_map in {index.name}")
        names = set()
        for name in weight_map.values():
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError(f"invalid weight shard name in {index.name}")
            names.add(name)
    else:
        names = {f"{stem}.{variant}.safetensors" if variant else basename}
    paths = [directory / name for name in sorted(names)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing Mochi weight shard: {directory.name}/{path.name}")
    return paths


def _check(directory: Path, file: str, expected: dict) -> dict:
    config = _read_json(directory / file)
    for key, value in expected.items():
        actual = config.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{directory.name}/{file}: {key}={actual!r}; expected {value!r}")
    return config


def validate_scheduler(directory: Path) -> None:
    data = _check(
        directory,
        "scheduler_config.json",
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "invert_sigmas": True,
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "use_dynamic_shifting": False,
        },
    )
    optional = {
        "shift_terminal": None,
        "use_karras_sigmas": False,
        "use_exponential_sigmas": False,
        "use_beta_sigmas": False,
        "time_shift_type": "exponential",
        "stochastic_sampling": False,
    }
    for key, default in optional.items():
        value = data.get(key, default)
        if type(value) is not type(default) or value != default:
            raise ValueError(f"Mochi scheduler does not support {key}={value!r}")


def load_config(root: Path) -> dict:
    _check(root, "model_index.json", {"_class_name": "MochiPipeline"})
    _check(
        root / "transformer",
        "config.json",
        {
            "_class_name": "MochiTransformer3DModel",
            "activation_fn": "swiglu",
            "attention_head_dim": 128,
            "in_channels": CHANNELS,
            "max_sequence_length": TEXT_LENGTH,
            "num_attention_heads": 24,
            "num_layers": 48,
            "out_channels": None,
            "patch_size": PATCH,
            "pooled_projection_dim": 1536,
            "qk_norm": "rms_norm",
            "text_embed_dim": 4096,
            "time_embed_dim": 256,
        },
    )
    _check(
        root / "text_encoder",
        "config.json",
        {
            "model_type": "t5",
            "feed_forward_proj": "gated-gelu",
            "d_model": 4096,
            "d_kv": 64,
            "d_ff": 10240,
            "num_heads": 64,
            "num_layers": 24,
            "vocab_size": 32128,
            "relative_attention_num_buckets": 32,
            "relative_attention_max_distance": 128,
            "layer_norm_epsilon": 1e-6,
            "pad_token_id": 0,
            "eos_token_id": 1,
        },
    )
    validate_scheduler(root / "scheduler")
    vae = _check(
        root / "vae",
        "config.json",
        {
            "_class_name": "AutoencoderKLMochi",
            "act_fn": "silu",
            "latent_channels": CHANNELS,
            "out_channels": 3,
            "decoder_block_out_channels": [128, 256, 512, 768],
            "layers_per_block": [3, 3, 4, 6, 3],
            "spatial_expansions": [2, 2, 2],
            "temporal_expansions": [1, 2, 3],
            "scaling_factor": 1.0,
        },
    )
    for key in ("latents_mean", "latents_std"):
        values = vae.get(key)
        if (
            not isinstance(values, list)
            or len(values) != CHANNELS
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 100 for v in values
            )
        ):
            raise ValueError(f"invalid Mochi {key}")
    if any(v <= 0 for v in vae["latents_std"]):
        raise ValueError("Mochi latent standard deviations must be positive")
    return vae


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safetensors format header limit


class SafetensorsDirectory:
    """Lazy, memory-mapped access to one component's safetensors with header validation."""

    def __init__(self, files: list[Path], *, expected_dtype: str | None = None) -> None:
        if not files:
            raise FileNotFoundError("no Mochi safetensors files were selected")
        self.directory = files[0].parent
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
                header = json.loads(handle.read(length), object_pairs_hook=_no_duplicate_keys)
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
                if expected_dtype is not None and dtype_name != expected_dtype:
                    raise ValueError(
                        f"{name}: unexpected stored dtype {dtype_name!r}; expected {expected_dtype}"
                    )
                shape = entry.get("shape")
                if not isinstance(shape, list) or any(
                    isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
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
        """Validate every required tensor's presence and exact shape from headers."""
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
