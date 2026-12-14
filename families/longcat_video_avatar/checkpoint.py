# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint loading, config validation, and preprocessing tables for LongCat-Video-Avatar 1.6."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np

BASE_LONGCAT_VIDEO_REPO = "meituan-longcat/LongCat-Video"
BASE_LONGCAT_VIDEO_REVISION = "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"
AVATAR_HF_REPO = "meituan-longcat/LongCat-Video-Avatar-1.6"
AVATAR_HF_REVISION = "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"

DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 832
DEFAULT_NUM_FRAMES = 93
DEFAULT_MAX_SEQ_LEN = 512
MAX_HEIGHT = 2048
MAX_WIDTH = 2048
MAX_NUM_FRAMES = 481
DEFAULT_FPS = 25.0
DEFAULT_NUM_STEPS = 8
DEFAULT_MIX_STEPS = 4
DEFAULT_MIX_ALPHA = 1.0
DEFAULT_FLOW_SHIFT = 7.0
DEFAULT_AUDIO_SAMPLE_RATE = 16000
DEFAULT_AUDIO_WINDOW = 5

_FLOATING_DTYPES = frozenset({"F32", "F16", "BF16"})

_DTYPE_INFO: dict[str, tuple[int, np.dtype | None]] = {
    "F32": (4, np.dtype("<f4")),
    "F16": (2, np.dtype("<f2")),
    "BF16": (2, None),
    "I64": (8, np.dtype("<i8")),
    "I32": (4, np.dtype("<i4")),
    "U8": (1, np.dtype("u1")),
}


def bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bits to float32."""
    bits = raw_u16.astype(np.uint32) << 16
    return bits.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 to raw uint16 BF16 bits."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    rounding_bias = ((bits >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    nan_mask = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((bits + rounding_bias) >> 16).astype(np.uint16)
    if np.any(nan_mask):
        rounded = np.where(nan_mask, np.uint16(0x7FC0), rounded)
    return rounded


_MAX_CONFIG_JSON_BYTES = 4 * 1024 * 1024
_MAX_SAFETENSORS_INDEX_JSON_BYTES = 32 * 1024 * 1024


def _strict_json_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def _read_bounded_bytes(path: Path, *, max_bytes: int, label: str) -> bytes:
    file_size = path.stat().st_size
    if file_size > max_bytes:
        raise ValueError(f"{label} {path} ({file_size} bytes) exceeds {max_bytes}-byte limit")
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} {path} exceeds {max_bytes}-byte limit")
    return raw


class SafetensorsStore:
    """Memory-mapped reader for single or sharded safetensors directories."""

    def __init__(self, directory: Path, single_file: str | None = None) -> None:
        self.directory = Path(directory)
        self._files: list[Any] = []
        self._mmaps: list[mmap.mmap] = []
        self._entries: dict[str, tuple[int, str, tuple[int, ...], int, int]] = {}

        indexed_weight_map: dict[str, str] | None = None
        if single_file is not None:
            paths = [self.directory / single_file]
        else:
            index_candidates = sorted(self.directory.glob("*.safetensors.index.json"))
            if index_candidates:
                raw_index = _read_bounded_bytes(
                    index_candidates[0],
                    max_bytes=_MAX_SAFETENSORS_INDEX_JSON_BYTES,
                    label="Safetensors index JSON",
                )
                if b"\x00" in raw_index:
                    raise ValueError(
                        f"Safetensors index JSON {index_candidates[0]} contains NUL byte"
                    )
                idx = json.loads(
                    raw_index.decode("utf-8"),
                    object_pairs_hook=_strict_json_pairs_hook,
                    parse_constant=_reject_json_constant,
                )
                if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
                    raise ValueError(f"Malformed safetensors index: {index_candidates[0]}")
                weight_map = idx["weight_map"]
                if not weight_map:
                    raise ValueError(f"Empty safetensors weight_map in {index_candidates[0]}")
                indexed_weight_map = {}
                for tname, sname in weight_map.items():
                    if (
                        not isinstance(tname, str)
                        or not tname
                        or not isinstance(sname, str)
                        or not sname
                        or Path(sname).is_absolute()
                        or Path(sname).name != sname
                        or not sname.endswith(".safetensors")
                    ):
                        raise ValueError(
                            f"Invalid weight_map entry ({tname!r} -> {sname!r}) in {index_candidates[0]}"
                        )
                    indexed_weight_map[tname] = sname
                shard_names = sorted(set(indexed_weight_map.values()))
                paths = [self.directory / name for name in shard_names]
            else:
                paths = sorted(self.directory.glob("*.safetensors"))
        if not paths:
            raise FileNotFoundError(f"No safetensors files found in {self.directory}")

        max_header_bytes = 100 * 1024 * 1024
        try:
            shard_names_by_idx: list[str] = []
            for shard_idx, path in enumerate(paths):
                shard_names_by_idx.append(path.name)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing safetensors shard: {path}")
                file_size = path.stat().st_size
                if file_size < 8:
                    raise ValueError(f"Truncated safetensors file {path}: {file_size} bytes")
                fh = path.open("rb")
                self._files.append(fh)
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                self._mmaps.append(mm)
                header_len = struct.unpack("<Q", mm[:8])[0]
                if header_len == 0 or header_len > max_header_bytes or header_len > file_size - 8:
                    raise ValueError(
                        f"Invalid safetensors header length {header_len} in {path} "
                        f"(file size {file_size})"
                    )
                header = json.loads(
                    mm[8 : 8 + header_len].decode("utf-8"),
                    object_pairs_hook=_strict_json_pairs_hook,
                    parse_constant=_reject_json_constant,
                )
                if not isinstance(header, dict):
                    raise ValueError(f"Safetensors header in {path} must be a JSON object")
                data_base = 8 + header_len
                shard_spans: list[tuple[int, int, str]] = []
                for name, meta in header.items():
                    if name == "__metadata__":
                        continue
                    if name in self._entries:
                        raise ValueError(
                            f"Duplicate safetensors tensor {name!r} in {self.directory}"
                        )
                    if not isinstance(meta, dict):
                        raise ValueError(f"Malformed safetensors metadata for {name!r} in {path}")
                    dtype_tag = meta.get("dtype")
                    if not isinstance(dtype_tag, str) or dtype_tag not in _DTYPE_INFO:
                        raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {name}")
                    raw_shape = meta.get("shape")
                    if not isinstance(raw_shape, list) or any(
                        type(d) is not int or d < 0 for d in raw_shape
                    ):
                        raise ValueError(f"Invalid safetensors shape {raw_shape!r} for {name}")
                    shape = tuple(raw_shape)
                    offsets = meta.get("data_offsets")
                    if (
                        not isinstance(offsets, list)
                        or len(offsets) != 2
                        or type(offsets[0]) is not int
                        or type(offsets[1]) is not int
                    ):
                        raise ValueError(f"Invalid safetensors data_offsets {offsets!r} for {name}")
                    start, end = offsets[0], offsets[1]
                    if start < 0 or end < start or data_base + end > file_size:
                        raise ValueError(
                            f"Out-of-bounds safetensors data_offsets [{start}, {end}] for {name} "
                            f"in {path} (file size {file_size})"
                        )
                    itemsize = _DTYPE_INFO[dtype_tag][0]
                    expected_nbytes = math.prod(shape) * itemsize
                    if end - start != expected_nbytes:
                        raise ValueError(
                            f"Safetensors byte length mismatch for {name}: "
                            f"offsets span {end - start} bytes, shape {shape}*{dtype_tag} requires "
                            f"{expected_nbytes} bytes"
                        )
                    shard_spans.append((start, end, name))
                    self._entries[name] = (
                        shard_idx,
                        dtype_tag,
                        shape,
                        data_base + start,
                        data_base + end,
                    )
                shard_spans.sort()
                prev_end = 0
                for start, end, name in shard_spans:
                    if start < prev_end:
                        raise ValueError(
                            f"Overlapping safetensors data_offsets for {name!r} in {path}: "
                            f"start {start} < previous end {prev_end}"
                        )
                    if start > prev_end:
                        raise ValueError(
                            f"Gap in safetensors data_offsets before {name!r} in {path}: "
                            f"start {start} != previous end {prev_end}"
                        )
                    prev_end = end
                expected_data_len = file_size - data_base
                if prev_end != expected_data_len:
                    raise ValueError(
                        f"Incomplete safetensors data layout in {path}: "
                        f"tensors end at {prev_end}, payload is {expected_data_len} bytes"
                    )
            if indexed_weight_map is not None:
                for tname, expected_shard in indexed_weight_map.items():
                    if tname not in self._entries:
                        raise KeyError(
                            f"Indexed tensor {tname!r} missing from shard {expected_shard!r}"
                        )
                    actual_shard = shard_names_by_idx[self._entries[tname][0]]
                    if actual_shard != expected_shard:
                        raise ValueError(
                            f"Indexed tensor {tname!r} declared in shard {expected_shard!r} "
                            f"but found in shard {actual_shard!r}"
                        )
                extra_unindexed = sorted(set(self._entries) - set(indexed_weight_map))
                if extra_unindexed:
                    raise ValueError(
                        f"Safetensors shards contain tensors missing from index weight_map: "
                        f"{extra_unindexed[:5]}"
                    )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for mm in self._mmaps:
            mm.close()
        for fh in self._files:
            fh.close()
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> SafetensorsStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self._entries

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def meta(self, name: str) -> tuple[str, tuple[int, ...]]:
        if name not in self._entries:
            raise KeyError(f"Tensor {name!r} not found in {self.directory}")
        _, dtype_tag, shape, _, _ = self._entries[name]
        return dtype_tag, shape

    def read_f32(self, name: str) -> np.ndarray:
        shard_idx, dtype_tag, shape, start, end = self._entries[name]
        buf = self._mmaps[shard_idx][start:end]
        if dtype_tag == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return bf16_u16_to_f32(u16)
        np_dt = _DTYPE_INFO[dtype_tag][1]
        assert np_dt is not None
        return np.frombuffer(buf, dtype=np_dt).reshape(shape).astype(np.float32, copy=True)

    def read_f16(self, name: str) -> np.ndarray:
        shard_idx, dtype_tag, shape, start, end = self._entries[name]
        buf = self._mmaps[shard_idx][start:end]
        if dtype_tag == "F16":
            return np.frombuffer(buf, dtype="<f2").reshape(shape).copy()
        return self.read_f32(name).astype(np.float16)

    def read_bf16_u16(self, name: str) -> np.ndarray:
        shard_idx, dtype_tag, shape, start, end = self._entries[name]
        buf = self._mmaps[shard_idx][start:end]
        if dtype_tag == "BF16":
            return np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()
        return f32_to_bf16_u16(self.read_f32(name))

    def iter_bf16_u16_rows(self, name: str, *, row_block: int = 4096):
        """Yield contiguous uint16 BF16 row blocks [r0:r1, cols] directly from the mmap."""
        if row_block <= 0:
            raise ValueError(f"row_block must be positive, got {row_block}")
        shard_idx, dtype_tag, shape, start, _ = self._entries[name]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D tensor for row streaming of {name!r}, got {shape}")
        rows, cols = shape
        itemsize, np_dt = _DTYPE_INFO[dtype_tag]
        row_bytes = cols * itemsize
        mm = self._mmaps[shard_idx]
        for row_start in range(0, rows, row_block):
            row_end = min(rows, row_start + row_block)
            byte_start = start + row_start * row_bytes
            byte_end = start + row_end * row_bytes
            chunk_shape = (row_end - row_start, cols)
            buf = mm[byte_start:byte_end]
            if dtype_tag == "BF16":
                yield np.ascontiguousarray(
                    np.frombuffer(buf, dtype=np.uint16).reshape(chunk_shape), dtype=np.uint16
                )
            else:
                assert np_dt is not None
                f32_chunk = (
                    np.frombuffer(buf, dtype=np_dt)
                    .reshape(chunk_shape)
                    .astype(np.float32, copy=False)
                )
                yield np.ascontiguousarray(f32_to_bf16_u16(f32_chunk), dtype=np.uint16)

    def read_scalar_f32(self, name: str) -> float:
        arr = self.read_f32(name)
        return float(arr.reshape(-1)[0])


@dataclass(frozen=True)
class DiTConfig:
    in_channels: int
    out_channels: int
    hidden_size: int
    depth: int
    num_heads: int
    caption_channels: int
    adaln_tembed_dim: int
    frequency_embedding_size: int
    patch_size: tuple[int, int, int]
    mlp_ratio: int
    text_tokens_zero_pad: bool
    audio_window: int
    audio_intermediate_dim: int
    audio_output_dim: int
    audio_context_tokens: int
    audio_blocks: int
    audio_channels: int
    audio_prenorm: bool
    vae_scale: int
    lora_rank: int


@dataclass(frozen=True)
class UMT5Config:
    vocab_size: int
    d_model: int
    d_kv: int
    d_ff: int
    num_layers: int
    num_heads: int
    relative_attention_num_buckets: int
    relative_attention_max_distance: int
    layer_norm_epsilon: float
    eos_token_id: int
    pad_token_id: int


@dataclass(frozen=True)
class WhisperConfig:
    d_model: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    num_mel_bins: int
    max_source_positions: int
    sampling_rate: int
    n_fft: int
    hop_length: int
    chunk_length_s: int


@dataclass(frozen=True)
class WanVaeConfig:
    base_dim: int
    z_dim: int
    dim_mult: tuple[int, ...]
    num_res_blocks: int
    temperal_downsample: tuple[bool, ...]
    scale_factor_temporal: int
    scale_factor_spatial: int
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]


@dataclass(frozen=True)
class SchedulerConfig:
    num_train_timesteps: int
    shift: float


@dataclass(frozen=True)
class CheckpointConfig:
    dit: DiTConfig
    umt5: UMT5Config
    whisper: WhisperConfig
    vae: WanVaeConfig
    scheduler: SchedulerConfig
    avatar_dir: Path
    base_dir: Path


AVATAR_BF16_ALLOW_PATTERNS: list[str] = [
    "config.json",
    "model_index.json",
    "base_model/*",
    "loraA/*",
    "loraB/*",
    "scheduler/*",
    "whisper-large-v3/config.json",
    "whisper-large-v3/preprocessor_config.json",
    "whisper-large-v3/model.safetensors",
]


def _is_numbered_safetensors_shard(name: str) -> bool:
    stem = name[: -len(".safetensors")] if name.endswith(".safetensors") else ""
    parts = stem.rsplit("-of-", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return False
    left = parts[0].rsplit("-", 1)
    return len(left) == 2 and left[1].isdigit()


def _missing_component_weights(
    component_dir: Path, rel_prefix: str, *, required_single: str | None = None
) -> list[str]:
    if not component_dir.is_dir():
        return [f"{rel_prefix}/"]
    if required_single is not None:
        return (
            []
            if (component_dir / required_single).is_file()
            else [f"{rel_prefix}/{required_single}"]
        )
    index_files = sorted(component_dir.glob("*.safetensors.index.json"))
    if len(index_files) > 1:
        return [f"{rel_prefix}/(multiple safetensors index files)"]
    if len(index_files) == 1:
        idx_path = index_files[0]
        try:
            idx_data = _read_json(idx_path)
            weight_map = idx_data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return [f"{rel_prefix}/{idx_path.name} (invalid weight_map)"]
            shards = sorted(set(weight_map.values()))
        except Exception:
            return [f"{rel_prefix}/{idx_path.name} (unreadable index)"]
        missing: list[str] = []
        for shard in shards:
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or not (component_dir / shard).is_file()
            ):
                missing.append(f"{rel_prefix}/{shard}")
        return missing
    st_files = sorted(component_dir.glob("*.safetensors"))
    if not st_files:
        return [f"{rel_prefix}/*.safetensors"]
    if any(_is_numbered_safetensors_shard(p.name) for p in st_files):
        return [f"{rel_prefix}/*.safetensors.index.json"]
    return []


def missing_avatar_files(path: Path) -> list[str]:
    """Return missing required files/shards for a LongCat-Video-Avatar snapshot."""
    missing: list[str] = []
    for rel in (
        "base_model/config.json",
        "scheduler/scheduler_config.json",
        "whisper-large-v3/config.json",
        "whisper-large-v3/preprocessor_config.json",
    ):
        if not (path / rel).is_file():
            missing.append(rel)
    missing.extend(_missing_component_weights(path / "base_model", "base_model"))
    missing.extend(
        _missing_component_weights(path / "loraA", "loraA", required_single="lora.safetensors")
    )
    missing.extend(
        _missing_component_weights(path / "loraB", "loraB", required_single="lora.safetensors")
    )
    missing.extend(
        _missing_component_weights(
            path / "whisper-large-v3", "whisper-large-v3", required_single="model.safetensors"
        )
    )
    return missing


def validate_avatar_snapshot(path: Path) -> bool:
    return not missing_avatar_files(path)


def missing_base_files(path: Path) -> list[str]:
    """Return missing required files/shards for a companion LongCat-Video snapshot."""
    missing: list[str] = []
    for rel in (
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "vae/config.json",
    ):
        if not (path / rel).is_file():
            missing.append(rel)
    missing.extend(_missing_component_weights(path / "text_encoder", "text_encoder"))
    missing.extend(_missing_component_weights(path / "vae", "vae"))
    return missing


def _has_base_components(path: Path) -> bool:
    return not missing_base_files(path)


def resolve_hf_snapshot(
    repo_id: str,
    revision: str,
    *,
    allow_patterns: list[str] | None = None,
    local_files_only: bool | None = None,
    validator: Callable[[Path], bool] | None = None,
    missing_fn: Callable[[Path], list[str]] | None = None,
) -> Path:
    """Resolve a pinned Hugging Face snapshot, completing partial caches online when allowed."""
    from huggingface_hub import snapshot_download

    if validator is None and missing_fn is None and allow_patterns == AVATAR_BF16_ALLOW_PATTERNS:
        missing_fn = missing_avatar_files

    def _missing(path: Path) -> list[str]:
        if missing_fn is not None:
            return missing_fn(path)
        if validator is not None and not validator(path):
            return ["required snapshot files"]
        return []

    kwargs: dict[str, Any] = {"repo_id": repo_id, "revision": revision, "token": False}
    if allow_patterns is not None:
        kwargs["allow_patterns"] = allow_patterns
    try:
        cached = Path(snapshot_download(**kwargs, local_files_only=True))
        missing = _missing(cached)
        if not missing:
            return cached
        if local_files_only is True:
            raise FileNotFoundError(
                f"Cached snapshot for {repo_id}@{revision} at {cached} is incomplete "
                f"(missing: {', '.join(missing[:8])})"
            )
    except FileNotFoundError:
        if local_files_only is True:
            raise
    except Exception:
        if local_files_only is True:
            raise
    resolved = Path(snapshot_download(**kwargs))
    missing = _missing(resolved)
    if missing:
        raise FileNotFoundError(
            f"Resolved snapshot for {repo_id}@{revision} at {resolved} is incomplete "
            f"(missing: {', '.join(missing[:8])})"
        )
    return resolved


def resolve_base_video_dir(
    avatar_dir: Path,
    *,
    base_dir: Path | None = None,
    repo_id: str = BASE_LONGCAT_VIDEO_REPO,
    revision: str = BASE_LONGCAT_VIDEO_REVISION,
    local_files_only: bool | None = None,
    allow_local_fallback: bool = True,
) -> Path:
    """Resolve companion meituan-longcat/LongCat-Video directory (tokenizer, text_encoder, vae)."""
    if base_dir is not None:
        missing = missing_base_files(base_dir)
        if missing:
            raise FileNotFoundError(
                f"Companion base directory {base_dir} is incomplete "
                f"(missing: {', '.join(missing[:8])})"
            )
        return base_dir

    if allow_local_fallback:
        if _has_base_components(avatar_dir):
            return avatar_dir

        sibling = avatar_dir.parent / "LongCat-Video"
        if _has_base_components(sibling):
            return sibling

    return resolve_hf_snapshot(
        repo_id,
        revision,
        allow_patterns=["tokenizer/*", "text_encoder/*", "vae/*"],
        local_files_only=local_files_only,
        missing_fn=missing_base_files,
    )


def validate_tokenizer_json(
    raw: bytes, *, vocab_limit: int, eos_id: int, pad_id: int
) -> dict[str, Any]:
    """Validate that tokenizer.json uses only components supported by Umt5UnigramTokenizer."""
    if b"\x00" in raw:
        raise ValueError("tokenizer.json must not contain NUL bytes")
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_strict_json_pairs_hook,
        parse_constant=_reject_json_constant,
    )
    if not isinstance(parsed, dict):
        raise ValueError("tokenizer.json root must be a JSON object")
    model = parsed.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram":
        raise ValueError(
            f"Expected Unigram UMT5 tokenizer, got {model.get('type') if isinstance(model, dict) else None!r}"
        )
    if "byte_fallback" in model and model["byte_fallback"] is not None:
        if type(model["byte_fallback"]) is not bool or model["byte_fallback"]:
            raise ValueError(
                f"Unsupported Unigram tokenizer byte_fallback={model['byte_fallback']!r}"
            )
    vocab = model.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("tokenizer.json Unigram vocab is missing or empty")
    if len(vocab) > vocab_limit:
        raise ValueError(
            f"tokenizer.json vocab size ({len(vocab)}) exceeds UMT5 embedding table ({vocab_limit})"
        )
    for idx, entry in enumerate(vocab):
        if (
            not isinstance(entry, list)
            or len(entry) < 2
            or not isinstance(entry[0], str)
            or isinstance(entry[1], bool)
            or not isinstance(entry[1], (int, float))
            or not math.isfinite(float(entry[1]))
        ):
            raise ValueError(f"Malformed Unigram vocab entry at index {idx} in tokenizer.json")
    unk_id = model["unk_id"] if "unk_id" in model else 2
    if type(unk_id) is not int or unk_id < 0 or unk_id >= len(vocab):
        raise ValueError(f"tokenizer.json unk_id ({unk_id!r}) out of range [0, {len(vocab)})")
    if eos_id < 0 or eos_id >= vocab_limit or pad_id < 0 or pad_id >= vocab_limit:
        raise ValueError("UMT5 eos_id/pad_id out of embedding vocabulary range")

    def _is_replace_multi_space(item: Any) -> bool:
        return (
            isinstance(item, dict)
            and item.get("type") == "Replace"
            and isinstance(item.get("pattern"), dict)
            and item["pattern"].get("Regex") == " {2,}"
            and item.get("content") == " "
        )

    def _check_normalizer(node: Any) -> None:
        if not isinstance(node, dict):
            raise ValueError("tokenizer.json normalizer must be an object matching UMT5 layout")
        ntype = node.get("type")
        if ntype == "NFKC":
            return
        if ntype == "Sequence":
            items = node.get("normalizers")
            if not isinstance(items, list):
                raise ValueError("tokenizer.json Sequence normalizer must be a list")
            if len(items) == 1 and _is_replace_multi_space(items[0]):
                return
            if (
                len(items) == 2
                and isinstance(items[0], dict)
                and items[0].get("type") == "NFKC"
                and _is_replace_multi_space(items[1])
            ):
                return
            raise ValueError(f"Unsupported tokenizer.json Sequence normalizer layout: {items!r}")
        raise ValueError(f"Unsupported tokenizer.json normalizer type: {ntype!r}")

    _check_normalizer(parsed.get("normalizer"))

    pre = parsed.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Metaspace":
        raise ValueError(f"Unsupported tokenizer.json pre_tokenizer (expected Metaspace): {pre!r}")
    if "replacement" in pre and pre["replacement"] is not None:
        if pre["replacement"] != "\u2581":
            raise ValueError(
                f"Unsupported Metaspace replacement {pre['replacement']!r}; expected U+2581"
            )
    prepend = pre.get("prepend_scheme")
    add_prefix = pre.get("add_prefix_space")
    if prepend is not None:
        if prepend != "always":
            raise ValueError(f"Unsupported Metaspace prepend_scheme={prepend!r}")
    elif add_prefix is not True:
        raise ValueError("Unsupported Metaspace pre_tokenizer without prepend_scheme='always'")
    if "split" in pre and type(pre["split"]) is not bool:
        raise ValueError(f"Unsupported Metaspace split={pre['split']!r}; expected boolean")

    if "post_processor" in parsed:
        post = parsed["post_processor"]
        if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
            raise ValueError(f"Unsupported tokenizer.json post_processor: {post!r}")
        single = post.get("single")
        if (
            not isinstance(single, list)
            or len(single) != 2
            or not isinstance(single[0], dict)
            or not isinstance(single[1], dict)
            or set(single[0].keys()) != {"Sequence"}
            or set(single[1].keys()) != {"SpecialToken"}
            or not isinstance(single[0].get("Sequence"), dict)
            or single[0]["Sequence"].get("id") != "A"
            or not isinstance(single[1].get("SpecialToken"), dict)
        ):
            raise ValueError(
                f"Unsupported tokenizer.json post_processor single template (expected [$A, <eos>]): {single!r}"
            )
        eos_key = single[1]["SpecialToken"].get("id")
        specials = post.get("special_tokens")
        eos_ids = (
            specials[eos_key].get("ids")
            if isinstance(eos_key, str)
            and isinstance(specials, dict)
            and isinstance(specials.get(eos_key), dict)
            else None
        )
        if (
            not isinstance(eos_ids, list)
            or len(eos_ids) != 1
            or isinstance(eos_ids[0], bool)
            or not isinstance(eos_ids[0], int)
            or eos_ids[0] != eos_id
        ):
            raise ValueError(
                f"Unsupported tokenizer.json post_processor EOS mapping for {eos_key!r} (expected [{eos_id}])"
            )

    added = parsed.get("added_tokens")
    if added is not None:
        if not isinstance(added, list):
            raise ValueError("tokenizer.json added_tokens must be a list")
        seen_ids: set[int] = set()
        seen_contents: set[str] = set()
        for tok in added:
            if not isinstance(tok, dict):
                raise ValueError("Malformed added_tokens entry in tokenizer.json")
            tid = tok.get("id")
            if type(tid) is not int or tid < 0 or tid >= vocab_limit:
                raise ValueError(
                    f"tokenizer.json added_token id ({tid!r}) out of range [0, {vocab_limit})"
                )
            content = tok.get("content")
            if not isinstance(content, str) or not content or len(content.encode("utf-8")) > 256:
                raise ValueError(
                    "tokenizer.json added_token content must be a non-empty string <= 256 UTF-8 bytes"
                )
            if tid in seen_ids:
                raise ValueError(f"Duplicate added_token id {tid} in tokenizer.json")
            if content in seen_contents:
                raise ValueError(f"Duplicate added_token content {content!r} in tokenizer.json")
            if tid < len(vocab) and vocab[tid][0] != content:
                raise ValueError(
                    f"tokenizer.json added_token id {tid} ({content!r}) aliases base vocab "
                    f"piece {vocab[tid][0]!r}"
                )
            seen_ids.add(tid)
            seen_contents.add(content)
            if tok.get("special") is not True:
                raise ValueError(f"Unsupported non-special added_token in tokenizer.json: {tok!r}")
            for flag in ("single_word", "lstrip", "rstrip", "normalized"):
                if flag in tok:
                    if type(tok[flag]) is not bool or tok[flag]:
                        raise ValueError(
                            f"Unsupported added_token flag {flag}={tok[flag]!r} in tokenizer.json"
                        )
    return parsed


_MAX_TOKENIZER_JSON_BYTES = 32 * 1024 * 1024


def resolve_tokenizer_json(
    tokenizer_dir: Path, *, vocab_limit: int, eos_id: int = 1, pad_id: int = 0
) -> bytes:
    """Load and validate tokenizer.json for the UMT5 SentencePiece Unigram tokenizer."""
    tok_json = tokenizer_dir / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(
            f"Required tokenizer.json not found in {tokenizer_dir}; "
            "unbounded AutoTokenizer fallback is disabled"
        )
    if tok_json.stat().st_size > _MAX_TOKENIZER_JSON_BYTES:
        raise ValueError(
            f"tokenizer.json ({tok_json.stat().st_size} bytes) exceeds 32 MiB runtime loader limit"
        )
    raw = _read_bounded_bytes(
        tok_json,
        max_bytes=_MAX_TOKENIZER_JSON_BYTES,
        label="tokenizer.json",
    )
    validate_tokenizer_json(raw, vocab_limit=vocab_limit, eos_id=eos_id, pad_id=pad_id)
    return raw


def _hertz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    safe_freq = np.maximum(freq, min_log_hertz)
    return np.where(
        freq >= min_log_hertz, min_log_mel + np.log(safe_freq / min_log_hertz) * logstep, mels
    )


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    return np.where(
        mels >= min_log_mel, min_log_hertz * np.exp(logstep * (mels - min_log_mel)), freq
    )


def compute_mel_filterbank_slaney(
    num_frequency_bins: int = 201,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    """Slaney mel filterbank [num_frequency_bins, num_mel_filters] matching WhisperFeatureExtractor.

    Adapted from Hugging Face Transformers ``audio_utils.py`` (Apache-2.0) / librosa (ISC) /
    torchaudio (BSD-2-Clause); see ``families/longcat_video_avatar/NOTICE`` for upstream notices.
    """
    mel_min = _hertz_to_mel_slaney(np.array(min_frequency, dtype=np.float64))
    mel_max = _hertz_to_mel_slaney(np.array(max_frequency, dtype=np.float64))
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(np.zeros(1, dtype=np.float64), np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    fb *= np.expand_dims(enorm, 0)
    return fb.astype(np.float32)


_MISSING = object()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required config file not found: {path}")
    raw = _read_bounded_bytes(
        path,
        max_bytes=_MAX_CONFIG_JSON_BYTES,
        label="Config JSON",
    )
    if b"\x00" in raw:
        raise ValueError(f"Config JSON {path} contains NUL byte")
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_strict_json_pairs_hook,
        parse_constant=_reject_json_constant,
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"Config JSON root in {path} must be an object")
    return parsed


def _req_int(cfg: dict[str, Any], key: str, *, default: Any = _MISSING) -> int:
    if key not in cfg:
        if default is _MISSING:
            raise KeyError(f"Missing required integer config key {key!r}")
        return int(default)
    val = cfg[key]
    if type(val) is not int:
        raise ValueError(f"Expected integer for config key {key!r}, got {val!r}")
    return val


def _req_float(cfg: dict[str, Any], key: str, *, default: Any = _MISSING) -> float:
    if key not in cfg:
        if default is _MISSING:
            raise KeyError(f"Missing required numeric config key {key!r}")
        return float(default)
    val = cfg[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric value for config key {key!r}, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Config key {key!r} must be finite, got {val!r}")
    return fval


def _req_bool(cfg: dict[str, Any], key: str, *, default: Any = _MISSING) -> bool:
    if key not in cfg:
        if default is _MISSING:
            raise KeyError(f"Missing required boolean config key {key!r}")
        return bool(default)
    val = cfg[key]
    if type(val) is not bool:
        raise ValueError(f"Expected boolean for config key {key!r}, got {val!r}")
    return val


def _req_int_tuple(cfg: dict[str, Any], key: str) -> tuple[int, ...]:
    if key not in cfg:
        raise KeyError(f"Missing required integer list config key {key!r}")
    raw = cfg[key]
    if not isinstance(raw, list) or any(type(x) is not int for x in raw):
        raise ValueError(f"Expected list of integers for config key {key!r}, got {raw!r}")
    return tuple(raw)


def _req_bool_tuple(cfg: dict[str, Any], key: str) -> tuple[bool, ...]:
    if key not in cfg:
        raise KeyError(f"Missing required boolean list config key {key!r}")
    raw = cfg[key]
    if not isinstance(raw, list) or any(type(x) is not bool for x in raw):
        raise ValueError(f"Expected list of booleans for config key {key!r}, got {raw!r}")
    return tuple(raw)


def _req_float_tuple(cfg: dict[str, Any], key: str) -> tuple[float, ...]:
    if key not in cfg:
        raise KeyError(f"Missing required float list config key {key!r}")
    raw = cfg[key]
    if not isinstance(raw, list):
        raise ValueError(f"Expected list of numbers for config key {key!r}, got {raw!r}")
    out: list[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ValueError(f"Expected finite number in config list {key!r}, got {x!r}")
        out.append(float(x))
    return tuple(out)


def _read_published_int(
    cfg: dict[str, Any], primary: str, alias: str | None = None, default: int | None = None
) -> int:
    has_primary = primary in cfg
    has_alias = alias is not None and alias in cfg
    if has_primary and cfg[primary] is None:
        raise ValueError(f"Expected integer for DiT config key {primary!r}, got None")
    if has_alias and cfg[alias] is None:  # type: ignore[index]
        raise ValueError(f"Expected integer for DiT config key {alias!r}, got None")
    if has_primary and has_alias and cfg[primary] != cfg[alias]:
        raise ValueError(
            f"Conflicting DiT config keys {primary}={cfg[primary]!r} vs {alias}={cfg[alias]!r}"
        )
    if has_primary:
        raw = cfg[primary]
    elif has_alias:
        assert alias is not None
        raw = cfg[alias]
    elif default is not None:
        raw = default
    else:
        raise KeyError(f"Missing required DiT config key {primary!r}")
    if type(raw) is not int:
        raise ValueError(f"Expected integer for DiT config key {primary!r}, got {raw!r}")
    return raw


def parse_dit_config(dit_j: dict[str, Any], lora_rank: int) -> DiTConfig:
    """Parse and validate published LongCatVideoAvatarTransformer3DModel config.json."""
    raw_patch = dit_j["patch_size"] if "patch_size" in dit_j else [1, 2, 2]
    if (
        not isinstance(raw_patch, list)
        or len(raw_patch) != 3
        or any(type(x) is not int or x <= 0 for x in raw_patch)
    ):
        raise ValueError(f"Unsupported DiT patch_size {raw_patch!r}; expected [1, p_h, p_w]")
    patch_size = (raw_patch[0], raw_patch[1], raw_patch[2])
    if patch_size[0] != 1:
        raise ValueError(f"Unsupported DiT patch_size {patch_size!r}; expected (1, p_h, p_w)")
    if _req_bool(dit_j, "audio_prenorm", default=False):
        raise ValueError("Unsupported audio_prenorm=True in DiT config")
    cp_split = dit_j.get("cp_split_hw")
    if cp_split is not None and (not isinstance(cp_split, list) or cp_split != [1, 1]):
        raise ValueError(f"Unsupported DiT cp_split_hw={cp_split!r}; expected null or [1, 1]")

    dit_cfg = DiTConfig(
        in_channels=_read_published_int(dit_j, "in_channels"),
        out_channels=_read_published_int(dit_j, "out_channels"),
        hidden_size=_read_published_int(dit_j, "hidden_size"),
        depth=_read_published_int(dit_j, "depth"),
        num_heads=_read_published_int(dit_j, "num_heads"),
        caption_channels=_read_published_int(dit_j, "caption_channels"),
        adaln_tembed_dim=_read_published_int(dit_j, "adaln_tembed_dim"),
        frequency_embedding_size=_read_published_int(dit_j, "frequency_embedding_size"),
        patch_size=patch_size,
        mlp_ratio=_read_published_int(dit_j, "mlp_ratio", default=4),
        text_tokens_zero_pad=_req_bool(dit_j, "text_tokens_zero_pad", default=True),
        audio_window=_read_published_int(dit_j, "audio_window", default=5),
        audio_intermediate_dim=_read_published_int(
            dit_j, "intermediate_dim", alias="audio_intermediate_dim", default=512
        ),
        audio_output_dim=_read_published_int(
            dit_j, "output_dim", alias="audio_output_dim", default=768
        ),
        audio_context_tokens=_read_published_int(
            dit_j, "context_tokens", alias="audio_context_tokens", default=32
        ),
        audio_blocks=_read_published_int(dit_j, "audio_block", alias="audio_blocks", default=5),
        audio_channels=_read_published_int(
            dit_j, "audio_channel", alias="audio_channels", default=1280
        ),
        audio_prenorm=False,
        vae_scale=_read_published_int(dit_j, "vae_scale", default=4),
        lora_rank=lora_rank,
    )
    if not dit_cfg.text_tokens_zero_pad:
        raise ValueError(
            "Unsupported DiT config text_tokens_zero_pad=False; native graph requires "
            "text_tokens_zero_pad=True"
        )
    if dit_cfg.depth <= 0 or dit_cfg.num_heads <= 0 or dit_cfg.hidden_size % dit_cfg.num_heads != 0:
        raise ValueError("Invalid DiT depth/num_heads/hidden_size geometry")
    head_dim = dit_cfg.hidden_size // dit_cfg.num_heads
    if head_dim < 6 or head_dim % 2 != 0:
        raise ValueError(f"DiT head_dim ({head_dim}) must be an even integer >= 6 for 3D RoPE")
    if dit_cfg.frequency_embedding_size <= 0 or dit_cfg.frequency_embedding_size % 2 != 0:
        raise ValueError("DiT frequency_embedding_size must be a positive even integer")
    if dit_cfg.audio_window <= 0 or dit_cfg.audio_window % 2 != 1:
        raise ValueError(
            f"DiT audio_window ({dit_cfg.audio_window}) must be a positive odd integer"
        )
    if dit_cfg.audio_blocks != 5:
        raise ValueError(
            f"Unsupported DiT audio_block ({dit_cfg.audio_blocks}); Whisper 5-band aggregation requires 5"
        )
    if dit_cfg.audio_context_tokens <= 0 or dit_cfg.audio_intermediate_dim <= 0:
        raise ValueError("DiT audio_proj dimensions must be positive")
    if dit_cfg.vae_scale < 2:
        raise ValueError(f"DiT vae_scale ({dit_cfg.vae_scale}) must be >= 2")
    return dit_cfg


def _expect_float_tensor(
    store: SafetensorsStore, name: str, expected_shape: tuple[int, ...], store_label: str
) -> None:
    if not store.has(name):
        raise KeyError(f"Missing required {store_label} tensor {name!r}")
    dtype_tag, shape = store.meta(name)
    if dtype_tag not in _FLOATING_DTYPES:
        raise ValueError(
            f"Expected floating-point dtype for {store_label} tensor {name!r}, got {dtype_tag!r}"
        )
    if shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {store_label} tensor {name!r}: expected {expected_shape}, got {shape}"
        )


def validate_checkpoint_tensors(cfg: CheckpointConfig, stores: dict[str, SafetensorsStore]) -> None:
    """Validate required tensor names, dtypes, and shapes across all checkpoint stores."""
    umt5 = stores["umt5"]
    u = cfg.umt5
    kv_dim = u.num_heads * u.d_kv
    _expect_float_tensor(umt5, "shared.weight", (u.vocab_size, u.d_model), "umt5")
    _expect_float_tensor(umt5, "encoder.final_layer_norm.weight", (u.d_model,), "umt5")
    for i in range(u.num_layers):
        p = f"encoder.block.{i}"
        _expect_float_tensor(
            umt5,
            f"{p}.layer.0.SelfAttention.relative_attention_bias.weight",
            (u.relative_attention_num_buckets, u.num_heads),
            "umt5",
        )
        _expect_float_tensor(umt5, f"{p}.layer.0.layer_norm.weight", (u.d_model,), "umt5")
        _expect_float_tensor(
            umt5, f"{p}.layer.0.SelfAttention.q.weight", (kv_dim, u.d_model), "umt5"
        )
        _expect_float_tensor(
            umt5, f"{p}.layer.0.SelfAttention.k.weight", (kv_dim, u.d_model), "umt5"
        )
        _expect_float_tensor(
            umt5, f"{p}.layer.0.SelfAttention.v.weight", (kv_dim, u.d_model), "umt5"
        )
        _expect_float_tensor(
            umt5, f"{p}.layer.0.SelfAttention.o.weight", (u.d_model, kv_dim), "umt5"
        )
        _expect_float_tensor(umt5, f"{p}.layer.1.layer_norm.weight", (u.d_model,), "umt5")
        _expect_float_tensor(
            umt5, f"{p}.layer.1.DenseReluDense.wi_0.weight", (u.d_ff, u.d_model), "umt5"
        )
        _expect_float_tensor(
            umt5, f"{p}.layer.1.DenseReluDense.wi_1.weight", (u.d_ff, u.d_model), "umt5"
        )
        _expect_float_tensor(
            umt5, f"{p}.layer.1.DenseReluDense.wo.weight", (u.d_model, u.d_ff), "umt5"
        )

    wh = stores["whisper"]
    w = cfg.whisper
    _expect_float_tensor(
        wh, "model.encoder.conv1.weight", (w.d_model, w.num_mel_bins, 3), "whisper"
    )
    _expect_float_tensor(wh, "model.encoder.conv1.bias", (w.d_model,), "whisper")
    _expect_float_tensor(wh, "model.encoder.conv2.weight", (w.d_model, w.d_model, 3), "whisper")
    _expect_float_tensor(wh, "model.encoder.conv2.bias", (w.d_model,), "whisper")
    _expect_float_tensor(
        wh, "model.encoder.embed_positions.weight", (w.max_source_positions, w.d_model), "whisper"
    )
    _expect_float_tensor(wh, "model.encoder.layer_norm.weight", (w.d_model,), "whisper")
    _expect_float_tensor(wh, "model.encoder.layer_norm.bias", (w.d_model,), "whisper")
    for i in range(w.encoder_layers):
        p = f"model.encoder.layers.{i}"
        _expect_float_tensor(wh, f"{p}.self_attn_layer_norm.weight", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn_layer_norm.bias", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn.q_proj.weight", (w.d_model, w.d_model), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn.q_proj.bias", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn.k_proj.weight", (w.d_model, w.d_model), "whisper")
        if wh.has(f"{p}.self_attn.k_proj.bias"):
            _expect_float_tensor(wh, f"{p}.self_attn.k_proj.bias", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn.v_proj.weight", (w.d_model, w.d_model), "whisper")
        _expect_float_tensor(wh, f"{p}.self_attn.v_proj.bias", (w.d_model,), "whisper")
        _expect_float_tensor(
            wh, f"{p}.self_attn.out_proj.weight", (w.d_model, w.d_model), "whisper"
        )
        _expect_float_tensor(wh, f"{p}.self_attn.out_proj.bias", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.final_layer_norm.weight", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.final_layer_norm.bias", (w.d_model,), "whisper")
        _expect_float_tensor(wh, f"{p}.fc1.weight", (w.encoder_ffn_dim, w.d_model), "whisper")
        _expect_float_tensor(wh, f"{p}.fc1.bias", (w.encoder_ffn_dim,), "whisper")
        _expect_float_tensor(wh, f"{p}.fc2.weight", (w.d_model, w.encoder_ffn_dim), "whisper")
        _expect_float_tensor(wh, f"{p}.fc2.bias", (w.d_model,), "whisper")

    vae = stores["vae"]
    v = cfg.vae
    channels_list = [v.base_dim * m for m in v.dim_mult]
    dec_channels = list(reversed(channels_list))
    temp_up = list(reversed(v.temperal_downsample))
    top_ch = channels_list[-1]
    num_levels = len(channels_list)

    def _expect_vae_resblock(prefix: str, in_ch: int, out_ch: int) -> None:
        _expect_float_tensor(vae, f"{prefix}.norm1.gamma", (in_ch, 1, 1, 1), "vae")
        _expect_float_tensor(vae, f"{prefix}.conv1.weight", (out_ch, in_ch, 3, 3, 3), "vae")
        _expect_float_tensor(vae, f"{prefix}.conv1.bias", (out_ch,), "vae")
        _expect_float_tensor(vae, f"{prefix}.norm2.gamma", (out_ch, 1, 1, 1), "vae")
        _expect_float_tensor(vae, f"{prefix}.conv2.weight", (out_ch, out_ch, 3, 3, 3), "vae")
        _expect_float_tensor(vae, f"{prefix}.conv2.bias", (out_ch,), "vae")
        if in_ch != out_ch or vae.has(f"{prefix}.conv_shortcut.weight"):
            _expect_float_tensor(
                vae, f"{prefix}.conv_shortcut.weight", (out_ch, in_ch, 1, 1, 1), "vae"
            )
            _expect_float_tensor(vae, f"{prefix}.conv_shortcut.bias", (out_ch,), "vae")

    def _expect_vae_attn(prefix: str, ch: int) -> None:
        _expect_float_tensor(vae, f"{prefix}.norm.gamma", (ch, 1, 1), "vae")
        _expect_float_tensor(vae, f"{prefix}.to_qkv.weight", (3 * ch, ch, 1, 1), "vae")
        _expect_float_tensor(vae, f"{prefix}.to_qkv.bias", (3 * ch,), "vae")
        _expect_float_tensor(vae, f"{prefix}.proj.weight", (ch, ch, 1, 1), "vae")
        _expect_float_tensor(vae, f"{prefix}.proj.bias", (ch,), "vae")

    _expect_float_tensor(vae, "encoder.conv_in.weight", (v.base_dim, 3, 3, 3, 3), "vae")
    _expect_float_tensor(vae, "encoder.conv_in.bias", (v.base_dim,), "vae")
    prev_ch = channels_list[0]
    blk_idx = 0
    for level, out_ch in enumerate(channels_list):
        for _ in range(v.num_res_blocks):
            _expect_vae_resblock(f"encoder.down_blocks.{blk_idx}", prev_ch, out_ch)
            prev_ch = out_ch
            blk_idx += 1
        if level < num_levels - 1:
            p = f"encoder.down_blocks.{blk_idx}.resample.1"
            _expect_float_tensor(vae, f"{p}.weight", (prev_ch, prev_ch, 3, 3), "vae")
            _expect_float_tensor(vae, f"{p}.bias", (prev_ch,), "vae")
            blk_idx += 1
    _expect_vae_resblock("encoder.mid_block.resnets.0", top_ch, top_ch)
    _expect_vae_attn("encoder.mid_block.attentions.0", top_ch)
    _expect_vae_resblock("encoder.mid_block.resnets.1", top_ch, top_ch)
    _expect_float_tensor(vae, "encoder.norm_out.gamma", (top_ch, 1, 1, 1), "vae")
    _expect_float_tensor(vae, "encoder.conv_out.weight", (2 * v.z_dim, top_ch, 3, 3, 3), "vae")
    _expect_float_tensor(vae, "encoder.conv_out.bias", (2 * v.z_dim,), "vae")
    _expect_float_tensor(vae, "quant_conv.weight", (2 * v.z_dim, 2 * v.z_dim, 1, 1, 1), "vae")
    _expect_float_tensor(vae, "quant_conv.bias", (2 * v.z_dim,), "vae")

    _expect_float_tensor(vae, "post_quant_conv.weight", (v.z_dim, v.z_dim, 1, 1, 1), "vae")
    _expect_float_tensor(vae, "post_quant_conv.bias", (v.z_dim,), "vae")
    _expect_float_tensor(vae, "decoder.conv_in.weight", (top_ch, v.z_dim, 3, 3, 3), "vae")
    _expect_float_tensor(vae, "decoder.conv_in.bias", (top_ch,), "vae")
    _expect_vae_resblock("decoder.mid_block.resnets.0", top_ch, top_ch)
    _expect_vae_attn("decoder.mid_block.attentions.0", top_ch)
    _expect_vae_resblock("decoder.mid_block.resnets.1", top_ch, top_ch)
    prev_ch = top_ch
    for level in range(num_levels):
        out_ch = dec_channels[level]
        has_spatial = level < num_levels - 1
        has_temporal = has_spatial and temp_up[level]
        for blk in range(v.num_res_blocks + 1):
            in_ch = prev_ch if blk == 0 else out_ch
            _expect_vae_resblock(f"decoder.up_blocks.{level}.resnets.{blk}", in_ch, out_ch)
        prev_ch = out_ch
        if has_temporal:
            tc = f"decoder.up_blocks.{level}.upsamplers.0.time_conv"
            _expect_float_tensor(vae, f"{tc}.weight", (2 * prev_ch, prev_ch, 3, 1, 1), "vae")
            _expect_float_tensor(vae, f"{tc}.bias", (2 * prev_ch,), "vae")
        if has_spatial:
            if prev_ch % 2 != 0:
                raise ValueError(f"VAE decoder upsampler channels ({prev_ch}) must be even")
            sp = f"decoder.up_blocks.{level}.upsamplers.0.resample.1"
            _expect_float_tensor(vae, f"{sp}.weight", (prev_ch // 2, prev_ch, 3, 3), "vae")
            _expect_float_tensor(vae, f"{sp}.bias", (prev_ch // 2,), "vae")
            prev_ch //= 2
    _expect_float_tensor(vae, "decoder.norm_out.gamma", (prev_ch, 1, 1, 1), "vae")
    _expect_float_tensor(vae, "decoder.conv_out.weight", (3, prev_ch, 3, 3, 3), "vae")
    _expect_float_tensor(vae, "decoder.conv_out.bias", (3,), "vae")

    dit = stores["dit"]
    d = cfg.dit
    pt, ph, pw = d.patch_size
    h = d.hidden_size
    head_dim = h // d.num_heads
    ffn_h = 256 * ((int(2 * (h * d.mlp_ratio) / 3) + 255) // 256)
    in_dim_first = d.audio_window * d.audio_blocks * d.audio_channels
    in_dim_vf = (d.audio_window - 1 + d.vae_scale) * d.audio_blocks * d.audio_channels
    _expect_float_tensor(dit, "x_embedder.proj.weight", (h, d.in_channels, pt, ph, pw), "dit")
    _expect_float_tensor(dit, "x_embedder.proj.bias", (h,), "dit")
    _expect_float_tensor(
        dit, "t_embedder.mlp.0.weight", (d.adaln_tembed_dim, d.frequency_embedding_size), "dit"
    )
    _expect_float_tensor(dit, "t_embedder.mlp.0.bias", (d.adaln_tembed_dim,), "dit")
    _expect_float_tensor(
        dit, "t_embedder.mlp.2.weight", (d.adaln_tembed_dim, d.adaln_tembed_dim), "dit"
    )
    _expect_float_tensor(dit, "t_embedder.mlp.2.bias", (d.adaln_tembed_dim,), "dit")
    _expect_float_tensor(dit, "y_embedder.y_proj.0.weight", (h, d.caption_channels), "dit")
    _expect_float_tensor(dit, "y_embedder.y_proj.0.bias", (h,), "dit")
    _expect_float_tensor(dit, "y_embedder.y_proj.2.weight", (h, h), "dit")
    _expect_float_tensor(dit, "y_embedder.y_proj.2.bias", (h,), "dit")
    _expect_float_tensor(
        dit, "audio_proj.proj1.weight", (d.audio_intermediate_dim, in_dim_first), "dit"
    )
    _expect_float_tensor(dit, "audio_proj.proj1.bias", (d.audio_intermediate_dim,), "dit")
    _expect_float_tensor(
        dit, "audio_proj.proj1_vf.weight", (d.audio_intermediate_dim, in_dim_vf), "dit"
    )
    _expect_float_tensor(dit, "audio_proj.proj1_vf.bias", (d.audio_intermediate_dim,), "dit")
    _expect_float_tensor(
        dit,
        "audio_proj.proj2.weight",
        (d.audio_intermediate_dim, d.audio_intermediate_dim),
        "dit",
    )
    _expect_float_tensor(dit, "audio_proj.proj2.bias", (d.audio_intermediate_dim,), "dit")
    _expect_float_tensor(
        dit,
        "audio_proj.proj3.weight",
        (d.audio_context_tokens * d.audio_output_dim, d.audio_intermediate_dim),
        "dit",
    )
    _expect_float_tensor(
        dit, "audio_proj.proj3.bias", (d.audio_context_tokens * d.audio_output_dim,), "dit"
    )
    if dit.has("audio_proj.norm.weight"):
        _expect_float_tensor(dit, "audio_proj.norm.weight", (d.audio_output_dim,), "dit")
        _expect_float_tensor(dit, "audio_proj.norm.bias", (d.audio_output_dim,), "dit")
    _expect_float_tensor(
        dit, "final_layer.adaLN_modulation.1.weight", (2 * h, d.adaln_tembed_dim), "dit"
    )
    _expect_float_tensor(dit, "final_layer.adaLN_modulation.1.bias", (2 * h,), "dit")
    _expect_float_tensor(
        dit, "final_layer.linear.weight", (pt * ph * pw * d.out_channels, h), "dit"
    )
    _expect_float_tensor(dit, "final_layer.linear.bias", (pt * ph * pw * d.out_channels,), "dit")
    for b in range(d.depth):
        p = f"blocks.{b}"
        _expect_float_tensor(
            dit, f"{p}.adaLN_modulation.1.weight", (6 * h, d.adaln_tembed_dim), "dit"
        )
        _expect_float_tensor(dit, f"{p}.adaLN_modulation.1.bias", (6 * h,), "dit")
        _expect_float_tensor(dit, f"{p}.attn.qkv.weight", (3 * h, h), "dit")
        _expect_float_tensor(dit, f"{p}.attn.qkv.bias", (3 * h,), "dit")
        _expect_float_tensor(dit, f"{p}.attn.q_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.attn.k_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.attn.proj.weight", (h, h), "dit")
        _expect_float_tensor(dit, f"{p}.attn.proj.bias", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.pre_crs_attn_norm.weight", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.pre_crs_attn_norm.bias", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.q_linear.weight", (h, h), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.q_linear.bias", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.kv_linear.weight", (2 * h, h), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.kv_linear.bias", (2 * h,), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.q_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.k_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.proj.weight", (h, h), "dit")
        _expect_float_tensor(dit, f"{p}.cross_attn.proj.bias", (h,), "dit")
        _expect_float_tensor(
            dit, f"{p}.audio_adaLN_modulation.1.weight", (3 * h, d.adaln_tembed_dim), "dit"
        )
        _expect_float_tensor(dit, f"{p}.audio_adaLN_modulation.1.bias", (3 * h,), "dit")
        _expect_float_tensor(dit, f"{p}.pre_video_crs_attn_norm.weight", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.pre_video_crs_attn_norm.bias", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.q_linear.weight", (h, h), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.q_linear.bias", (h,), "dit")
        _expect_float_tensor(
            dit, f"{p}.audio_cross_attn.kv_linear.weight", (2 * h, d.audio_output_dim), "dit"
        )
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.kv_linear.bias", (2 * h,), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.q_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.k_norm.weight", (head_dim,), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.proj.weight", (h, h), "dit")
        _expect_float_tensor(dit, f"{p}.audio_cross_attn.proj.bias", (h,), "dit")
        _expect_float_tensor(dit, f"{p}.ffn.w1.weight", (ffn_h, h), "dit")
        _expect_float_tensor(dit, f"{p}.ffn.w2.weight", (h, ffn_h), "dit")
        _expect_float_tensor(dit, f"{p}.ffn.w3.weight", (ffn_h, h), "dit")

    supported_lora_targets = {
        f"blocks.{b}.{suffix}"
        for b in range(d.depth)
        for suffix in (
            "attn.qkv",
            "attn.proj",
            "cross_attn.q_linear",
            "cross_attn.kv_linear",
            "cross_attn.proj",
            "ffn.w1",
            "ffn.w2",
            "ffn.w3",
        )
    }

    for lora_label in ("lora_a", "lora_b"):
        lora_store = stores[lora_label]
        consumed_keys: set[str] = set()
        adapter_count = 0
        for key in lora_store.keys():
            if not key.endswith(".lora_down.weight"):
                continue
            adapter_count += 1
            consumed_keys.add(key)
            pref = key[: -len(".lora_down.weight")]
            if not pref.startswith("lora___lorahyphen___"):
                raise ValueError(f"Unexpected {lora_label} tensor prefix {pref!r}")
            mod_name = pref[len("lora___lorahyphen___") :].replace("___lorahyphen___", ".")
            if pref != lora_key_prefix(mod_name):
                raise ValueError(
                    f"Non-canonical {lora_label} tensor prefix {pref!r} for module {mod_name!r}"
                )
            if mod_name not in supported_lora_targets:
                raise ValueError(
                    f"{lora_label} targets unsupported DiT projection {mod_name!r}; "
                    "only transformer block attn, text cross_attn, and ffn projections are supported"
                )
            base_key = f"{mod_name}.weight"
            if not dit.has(base_key):
                raise KeyError(
                    f"{lora_label} adapts missing DiT weight {base_key!r} (from {key!r})"
                )
            _, base_shape = dit.meta(base_key)
            down_dt, down_shape = lora_store.meta(key)
            if down_dt not in _FLOATING_DTYPES or len(down_shape) != 2 or down_shape[0] <= 0:
                raise ValueError(f"Invalid {lora_label} tensor {key!r}: {down_dt} {down_shape}")
            if len(base_shape) != 2 or down_shape[1] != base_shape[1]:
                raise ValueError(
                    f"{lora_label} {key!r} in_features {down_shape} != base {base_shape}"
                )
            alpha_key = f"{pref}.alpha_scale"
            if lora_store.has(alpha_key):
                alpha_dt, alpha_shape = lora_store.meta(alpha_key)
                if alpha_dt not in _FLOATING_DTYPES or math.prod(alpha_shape) != 1:
                    raise ValueError(
                        f"Invalid {lora_label} tensor {alpha_key!r}: {alpha_dt} {alpha_shape}"
                    )
                consumed_keys.add(alpha_key)
            up_key = f"{pref}.lora_up.weight"
            if lora_store.has(up_key):
                up_dt, up_shape = lora_store.meta(up_key)
                if up_dt not in _FLOATING_DTYPES or up_shape != (base_shape[0], down_shape[0]):
                    raise ValueError(
                        f"{lora_label} {up_key!r} shape {up_shape} != {(base_shape[0], down_shape[0])}"
                    )
                consumed_keys.add(up_key)
            else:
                idx = 0
                block_ranks: list[int] = []
                total_out = 0
                while lora_store.has(f"{pref}.lora_up.blocks.{idx}.weight"):
                    blk_key = f"{pref}.lora_up.blocks.{idx}.weight"
                    blk_dt, blk_shape = lora_store.meta(blk_key)
                    if blk_dt not in _FLOATING_DTYPES or len(blk_shape) != 2:
                        raise ValueError(
                            f"Invalid {lora_label} tensor {blk_key!r}: {blk_dt} {blk_shape}"
                        )
                    total_out += blk_shape[0]
                    block_ranks.append(blk_shape[1])
                    consumed_keys.add(blk_key)
                    idx += 1
                if (
                    idx == 0
                    or total_out != base_shape[0]
                    or down_shape[0] % idx != 0
                    or any(r != down_shape[0] // idx for r in block_ranks)
                ):
                    raise ValueError(
                        f"{lora_label} split lora_up blocks for {mod_name!r} disagree with "
                        f"base {base_shape} and equal-chunk down {down_shape} (block ranks {block_ranks})"
                    )
        if adapter_count == 0:
            raise ValueError(f"{lora_label}/lora.safetensors contains no LoRA adapters")
        extra_keys = sorted(set(lora_store.keys()) - consumed_keys)
        if extra_keys:
            raise ValueError(
                f"{lora_label}/lora.safetensors contains unexpected or orphaned tensors: "
                f"{extra_keys[:5]}"
            )


def open_whisper_store(whisper_dir: Path) -> SafetensorsStore:
    """Open the canonical Whisper safetensors file, ignoring alternate fp32/.bin variants."""
    single_file = "model.safetensors" if (whisper_dir / "model.safetensors").is_file() else None
    return SafetensorsStore(whisper_dir, single_file=single_file)


def load_and_validate_checkpoint(
    avatar_dir: Path,
    *,
    base_dir: Path | None = None,
) -> tuple[CheckpointConfig, dict[str, SafetensorsStore], bytes]:
    """Validate and open all checkpoint safetensors stores for LongCat-Video-Avatar 1.6."""
    avatar_dir = Path(avatar_dir)
    base_dir = resolve_base_video_dir(avatar_dir, base_dir=base_dir)

    dit_j = _read_json(avatar_dir / "base_model" / "config.json")
    umt5_j = _read_json(base_dir / "text_encoder" / "config.json")
    wh_j = _read_json(avatar_dir / "whisper-large-v3" / "config.json")
    pp_path = avatar_dir / "whisper-large-v3" / "preprocessor_config.json"
    pp_j = _read_json(pp_path) if pp_path.is_file() else {}
    vae_j = _read_json(base_dir / "vae" / "config.json")
    sched_path = avatar_dir / "scheduler" / "scheduler_config.json"
    sched_j = _read_json(sched_path)

    stores: dict[str, SafetensorsStore] = {}
    try:
        stores["lora_a"] = SafetensorsStore(avatar_dir / "loraA", single_file="lora.safetensors")
        stores["lora_b"] = SafetensorsStore(avatar_dir / "loraB", single_file="lora.safetensors")
        sample_down = next(
            (
                k
                for k in stores["lora_a"].keys()
                if k.endswith(".ffn___lorahyphen___w1.lora_down.weight")
            ),
            next((k for k in stores["lora_a"].keys() if k.endswith(".lora_down.weight")), None),
        )
        if sample_down is None:
            raise ValueError("loraA/lora.safetensors contains no lora_down.weight tensors")
        _, down_shape = stores["lora_a"].meta(sample_down)
        if len(down_shape) != 2 or down_shape[0] <= 0:
            raise ValueError(f"Invalid LoRA down shape {down_shape!r} for {sample_down!r}")
        lora_rank = int(down_shape[0])

        dit_cfg = parse_dit_config(dit_j, lora_rank=lora_rank)

        umt5_ff_proj = (
            umt5_j["feed_forward_proj"] if "feed_forward_proj" in umt5_j else "gated-gelu"
        )
        if not isinstance(umt5_ff_proj, str) or umt5_ff_proj != "gated-gelu":
            raise ValueError(
                f"Unsupported UMT5 feed_forward_proj {umt5_ff_proj!r}; expected 'gated-gelu'"
            )
        umt5_cfg = UMT5Config(
            vocab_size=_req_int(umt5_j, "vocab_size"),
            d_model=_req_int(umt5_j, "d_model"),
            d_kv=_req_int(umt5_j, "d_kv"),
            d_ff=_req_int(umt5_j, "d_ff"),
            num_layers=_req_int(umt5_j, "num_layers"),
            num_heads=_req_int(umt5_j, "num_heads"),
            relative_attention_num_buckets=_req_int(
                umt5_j, "relative_attention_num_buckets", default=32
            ),
            relative_attention_max_distance=_req_int(
                umt5_j, "relative_attention_max_distance", default=128
            ),
            layer_norm_epsilon=_req_float(umt5_j, "layer_norm_epsilon", default=1e-6),
            eos_token_id=_req_int(umt5_j, "eos_token_id", default=1),
            pad_token_id=_req_int(umt5_j, "pad_token_id", default=0),
        )
        if (
            umt5_cfg.vocab_size <= 0
            or umt5_cfg.d_model <= 0
            or umt5_cfg.d_kv <= 0
            or umt5_cfg.d_ff <= 0
            or umt5_cfg.num_layers <= 0
            or umt5_cfg.num_heads <= 0
            or umt5_cfg.relative_attention_num_buckets < 4
            or umt5_cfg.relative_attention_num_buckets % 4 != 0
            or umt5_cfg.relative_attention_max_distance
            <= (umt5_cfg.relative_attention_num_buckets // 4)
            or umt5_cfg.layer_norm_epsilon <= 0.0
        ):
            raise ValueError(
                "Invalid UMT5 config dimensions, epsilon, or relative-attention bucket geometry"
            )

        pp_feature_size = _req_int(pp_j, "feature_size") if "feature_size" in pp_j else None
        if "num_mel_bins" in wh_j:
            num_mel_bins = _req_int(wh_j, "num_mel_bins")
            if pp_feature_size is not None and pp_feature_size != num_mel_bins:
                raise ValueError(
                    f"Whisper config num_mel_bins ({num_mel_bins}) disagrees with "
                    f"preprocessor_config feature_size ({pp_feature_size})"
                )
        else:
            num_mel_bins = pp_feature_size if pp_feature_size is not None else 128
        whisper_act = wh_j.get("activation_function", "gelu")
        if not isinstance(whisper_act, str) or whisper_act != "gelu":
            raise ValueError(
                f"Unsupported Whisper activation_function {whisper_act!r}; expected 'gelu'"
            )
        if "padding_value" in pp_j:
            pad_val = _req_float(pp_j, "padding_value")
            if pad_val != 0.0:
                raise ValueError(
                    f"Unsupported Whisper preprocessor padding_value={pad_val!r}; "
                    "native frontend requires zero-padding (0.0)"
                )
        whisper_cfg = WhisperConfig(
            d_model=_req_int(wh_j, "d_model"),
            encoder_layers=_req_int(wh_j, "encoder_layers"),
            encoder_attention_heads=_req_int(wh_j, "encoder_attention_heads"),
            encoder_ffn_dim=_req_int(wh_j, "encoder_ffn_dim"),
            num_mel_bins=num_mel_bins,
            max_source_positions=_req_int(wh_j, "max_source_positions", default=1500),
            sampling_rate=_req_int(pp_j, "sampling_rate", default=16000),
            n_fft=_req_int(pp_j, "n_fft", default=400),
            hop_length=_req_int(pp_j, "hop_length", default=160),
            chunk_length_s=_req_int(pp_j, "chunk_length", default=30),
        )
        if whisper_cfg.encoder_layers < 4 or whisper_cfg.encoder_layers % 4 != 0:
            raise ValueError(
                f"Whisper encoder_layers ({whisper_cfg.encoder_layers}) must be a positive multiple of 4"
            )
        if (
            whisper_cfg.d_model <= 0
            or whisper_cfg.encoder_attention_heads <= 0
            or whisper_cfg.encoder_ffn_dim <= 0
            or whisper_cfg.num_mel_bins <= 0
            or whisper_cfg.d_model % whisper_cfg.encoder_attention_heads != 0
        ):
            raise ValueError("Invalid Whisper d_model / encoder_attention_heads / ffn geometry")
        if (
            whisper_cfg.n_fft <= 0
            or whisper_cfg.n_fft % 2 != 0
            or whisper_cfg.hop_length <= 0
            or whisper_cfg.chunk_length_s <= 0
            or whisper_cfg.sampling_rate <= 0
            or whisper_cfg.max_source_positions <= 0
        ):
            raise ValueError("Whisper frontend parameters must be positive (and n_fft even)")
        if (
            whisper_cfg.chunk_length_s * whisper_cfg.sampling_rate
            != whisper_cfg.max_source_positions * 2 * whisper_cfg.hop_length
        ):
            raise ValueError(
                "Whisper mel geometry mismatch: chunk_length_s * sampling_rate must equal "
                "2 * max_source_positions * hop_length"
            )
        if whisper_cfg.sampling_rate != 4 * whisper_cfg.hop_length * int(DEFAULT_FPS):
            raise ValueError(
                f"Whisper encoder rate mismatch: sampling_rate ({whisper_cfg.sampling_rate}) "
                f"must equal 4 * hop_length ({whisper_cfg.hop_length}) * fps ({int(DEFAULT_FPS)}) "
                "(2 Whisper encoder positions per video frame)"
            )

        base_dim = _req_int(vae_j, "base_dim")
        dim_mult = _req_int_tuple(vae_j, "dim_mult")
        temperal_downsample = _req_bool_tuple(vae_j, "temperal_downsample")
        latents_mean = _req_float_tuple(vae_j, "latents_mean")
        latents_std = _req_float_tuple(vae_j, "latents_std")
        z_dim = _req_int(vae_j, "z_dim")
        num_res_blocks = _req_int(vae_j, "num_res_blocks", default=2)
        if base_dim <= 0 or base_dim % 2 != 0:
            raise ValueError(f"VAE base_dim ({base_dim}) must be a positive even integer")
        if len(dim_mult) < 2 or any(m <= 0 for m in dim_mult):
            raise ValueError(f"VAE dim_mult ({dim_mult!r}) must contain at least 2 positive ints")
        if len(temperal_downsample) != len(dim_mult) - 1:
            raise ValueError(
                f"VAE temperal_downsample length ({len(temperal_downsample)}) must equal "
                f"len(dim_mult) - 1 ({len(dim_mult) - 1})"
            )
        if z_dim <= 0 or num_res_blocks < 1:
            raise ValueError("VAE z_dim and num_res_blocks must be positive")
        if len(latents_mean) != z_dim or len(latents_std) != z_dim:
            raise ValueError("VAE latents_mean/latents_std length must match z_dim")
        mean_f32 = np.asarray(latents_mean, dtype=np.float32)
        std_f32 = np.asarray(latents_std, dtype=np.float32)
        if not np.all(np.isfinite(mean_f32)):
            raise ValueError("VAE latents_mean must be finite in FP32")
        if not np.all(np.isfinite(std_f32)) or np.any(std_f32 <= 0.0):
            raise ValueError("VAE latents_std must be strictly positive and finite in FP32")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            inv_std_f32 = np.float32(1.0) / std_f32
        if not np.all(np.isfinite(inv_std_f32)):
            raise ValueError("VAE 1/latents_std overflows FP32")
        scale_factor_temporal = 2 ** sum(1 for x in temperal_downsample if x)
        if scale_factor_temporal < 2:
            raise ValueError(f"VAE temporal scale factor ({scale_factor_temporal}) must be >= 2")
        vae_cfg = WanVaeConfig(
            base_dim=base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_downsample=temperal_downsample,
            scale_factor_temporal=scale_factor_temporal,
            scale_factor_spatial=2 ** (len(dim_mult) - 1),
            latents_mean=latents_mean,
            latents_std=latents_std,
        )

        for unsupported_flag in (
            "use_dynamic_shifting",
            "invert_sigmas",
            "use_karras_sigmas",
            "use_beta_sigmas",
            "use_exponential_sigmas",
            "stochastic_sampling",
        ):
            flag_val = sched_j.get(unsupported_flag, False)
            if type(flag_val) is not bool or flag_val:
                raise ValueError(
                    f"Unsupported scheduler {unsupported_flag}={flag_val!r}; "
                    "runtime implements deterministic static flow shift only"
                )
        if "shift_terminal" in sched_j and sched_j["shift_terminal"] is not None:
            raise ValueError(
                f"Unsupported scheduler shift_terminal={sched_j['shift_terminal']!r}; "
                "runtime implements static flow shift without terminal rescaling"
            )
        sched_cfg = SchedulerConfig(
            num_train_timesteps=_req_int(sched_j, "num_train_timesteps", default=1000),
            shift=_req_float(sched_j, "shift", default=1.0),
        )
        validate_bf16_distill_schedule(
            DEFAULT_NUM_STEPS,
            num_train_timesteps=sched_cfg.num_train_timesteps,
            shift=sched_cfg.shift,
        )

        if dit_cfg.caption_channels != umt5_cfg.d_model:
            raise ValueError(
                f"DiT caption_channels ({dit_cfg.caption_channels}) != UMT5 d_model ({umt5_cfg.d_model})"
            )
        if dit_cfg.audio_channels != whisper_cfg.d_model:
            raise ValueError(
                f"DiT audio_channels ({dit_cfg.audio_channels}) != Whisper d_model ({whisper_cfg.d_model})"
            )
        if dit_cfg.in_channels != vae_cfg.z_dim or dit_cfg.out_channels != vae_cfg.z_dim:
            raise ValueError("DiT in/out channels must match VAE z_dim")
        if dit_cfg.vae_scale != vae_cfg.scale_factor_temporal:
            raise ValueError("DiT vae_scale must match VAE temporal scale factor")

        stores["dit"] = SafetensorsStore(avatar_dir / "base_model")
        stores["umt5"] = SafetensorsStore(base_dir / "text_encoder")
        stores["whisper"] = open_whisper_store(avatar_dir / "whisper-large-v3")
        stores["vae"] = SafetensorsStore(base_dir / "vae")

        tokenizer_bytes = resolve_tokenizer_json(
            base_dir / "tokenizer",
            vocab_limit=umt5_cfg.vocab_size,
            eos_id=umt5_cfg.eos_token_id,
            pad_id=umt5_cfg.pad_token_id,
        )

        cfg = CheckpointConfig(
            dit=dit_cfg,
            umt5=umt5_cfg,
            whisper=whisper_cfg,
            vae=vae_cfg,
            scheduler=sched_cfg,
            avatar_dir=avatar_dir,
            base_dir=base_dir,
        )
        validate_checkpoint_tensors(cfg, stores)
        return cfg, stores, tokenizer_bytes
    except Exception:
        for store in stores.values():
            store.close()
        raise


def lora_key_prefix(module_name: str) -> str:
    """Map dotted DiT module path (e.g. 'blocks.0.attn.qkv') to LongCat LoRA key prefix."""
    return "lora___lorahyphen___" + module_name.replace(".", "___lorahyphen___")


def load_lora_matrices(
    store: SafetensorsStore, module_name: str
) -> tuple[np.ndarray, list[np.ndarray], float] | None:
    """Return unscaled (down_f32 [n_sep*r, in], [up_0_f32, ...], alpha_scale) or None."""
    prefix = lora_key_prefix(module_name)
    down_key = f"{prefix}.lora_down.weight"
    if not store.has(down_key):
        return None
    down = store.read_f32(down_key)
    if down.ndim != 2:
        raise ValueError(f"Expected 2D LoRA down weight for {module_name}, got shape {down.shape}")
    alpha_key = f"{prefix}.alpha_scale"
    alpha_scale = store.read_scalar_f32(alpha_key) if store.has(alpha_key) else 1.0
    if not math.isfinite(alpha_scale):
        raise ValueError(f"Non-finite LoRA alpha_scale {alpha_scale!r} for {module_name}")

    up_key = f"{prefix}.lora_up.weight"
    if store.has(up_key):
        up = store.read_f32(up_key)
        if up.ndim != 2:
            raise ValueError(f"Expected 2D LoRA up weight for {module_name}, got shape {up.shape}")
        return down, [up], float(alpha_scale)

    blocks: list[np.ndarray] = []
    idx = 0
    while store.has(f"{prefix}.lora_up.blocks.{idx}.weight"):
        up = store.read_f32(f"{prefix}.lora_up.blocks.{idx}.weight")
        if up.ndim != 2:
            raise ValueError(
                f"Expected 2D LoRA up block {idx} weight for {module_name}, got shape {up.shape}"
            )
        blocks.append(up)
        idx += 1
    if not blocks:
        raise KeyError(f"LoRA module {module_name!r} has lora_down.weight but no lora_up weights")
    return down, blocks, float(alpha_scale)


def distill_sigmas_and_timesteps(
    num_steps: int,
    num_train_timesteps: int = 1000,
    shift: float = DEFAULT_FLOW_SHIFT,
    use_distill_8: bool = True,
) -> tuple[list[float], list[float]]:
    """Compute exact LongCat-Video-Avatar 1.6 sigmas (len num_steps+1) and timesteps (len num_steps)."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if use_distill_8 and num_steps == 8:
        base_lin = np.linspace(0.0, 1.0, num_train_timesteps, dtype=np.float32)[::-1]
        step_stride = num_train_timesteps // 8
        indices = [num_train_timesteps - round((k + 1) * step_stride) for k in range(8)]
        raw_sigmas = [float(base_lin[i]) for i in reversed(indices)]
    else:
        raw_sigmas = np.linspace(
            1.0, 1.0 / float(num_train_timesteps), num_steps, dtype=np.float32
        ).tolist()

    sigmas = [float(shift * s / (1.0 + (shift - 1.0) * s)) for s in raw_sigmas]
    timesteps = [s * float(num_train_timesteps) for s in sigmas]
    sigmas.append(0.0)
    return sigmas, timesteps


def validate_bf16_distill_schedule(
    num_steps: int,
    *,
    num_train_timesteps: int = 1000,
    shift: float = DEFAULT_FLOW_SHIFT,
    use_distill_8: bool = True,
) -> None:
    """Validate that runtime-equivalent BF16 timesteps are finite, positive, and strictly decreasing."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if num_train_timesteps < 8 or not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(
            f"Invalid scheduler parameters: num_train_timesteps={num_train_timesteps}, shift={shift}"
        )
    # Match C++ runtime build_distill_schedule arithmetic (double raw sigmas + FP32 flow_shift).
    shift_d = float(np.float32(shift))
    if not math.isfinite(shift_d) or shift_d <= 0.0:
        raise ValueError(f"Invalid FP32 scheduler shift: {shift}")
    if use_distill_8 and num_steps == 8:
        stride = num_train_timesteps // 8
        raw_sigmas: list[float] = []
        for idx in range(7, -1, -1):
            d_idx = num_train_timesteps - (idx + 1) * stride
            rev_pos = num_train_timesteps - 1 - d_idx
            raw_sigmas.append(float(rev_pos) / float(num_train_timesteps - 1))
    elif num_steps == 1:
        raw_sigmas = [1.0]
    else:
        end = 1.0 / float(num_train_timesteps)
        raw_sigmas = [1.0 + (end - 1.0) * float(k) / float(num_steps - 1) for k in range(num_steps)]
    timesteps = [
        float(np.float32((shift_d * s) / (1.0 + (shift_d - 1.0) * s) * float(num_train_timesteps)))
        for s in raw_sigmas
    ]
    t_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(np.asarray(timesteps, dtype=np.float32)))
    prev = float("inf")
    for val in t_bf16.tolist():
        if not math.isfinite(val) or val <= 0.0 or not (val < prev):
            raise ValueError(
                f"Scheduler (num_steps={num_steps}, num_train_timesteps={num_train_timesteps}, "
                f"shift={shift}) collapses to repeated or invalid BF16 timesteps"
            )
        prev = val


def compute_rope_3d_cos_sin(
    n_t: int,
    n_h: int,
    n_w: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute 3D RoPE cos/sin [1, 1, n_t*n_h*n_w, head_dim] matching LongCatVideo RotaryPosEmbed."""
    # Upstream split: head_dim = 128 -> dim_t = head_dim - 2*(head_dim//3)? Let's verify exact split!
    dim_h = (head_dim // 6) * 2
    dim_w = (head_dim // 6) * 2
    dim_t = head_dim - dim_h - dim_w

    def _freqs_1d(dim: int, length: int) -> np.ndarray:
        inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim)))
        pos = np.arange(length, dtype=np.float64)
        angles = np.outer(pos, inv_freq)  # [length, dim/2]
        return np.repeat(angles, 2, axis=-1)  # [length, dim]

    ft = _freqs_1d(dim_t, n_t)  # [n_t, dim_t]
    fh = _freqs_1d(dim_h, n_h)  # [n_h, dim_h]
    fw = _freqs_1d(dim_w, n_w)  # [n_w, dim_w]

    gt = np.broadcast_to(ft[:, None, None, :], (n_t, n_h, n_w, dim_t))
    gh = np.broadcast_to(fh[None, :, None, :], (n_t, n_h, n_w, dim_h))
    gw = np.broadcast_to(fw[None, None, :, :], (n_t, n_h, n_w, dim_w))
    angles = np.concatenate([gt, gh, gw], axis=-1).reshape(1, 1, n_t * n_h * n_w, head_dim)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
