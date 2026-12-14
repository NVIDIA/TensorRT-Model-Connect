# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration, geometry, tokenizer, and schedule contracts for CogView4.

This module uses only the Python standard library so dependency-free CPU support
tests can exercise every validation rule without importing TensorRT or NumPy.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_MAX_SEQUENCE_LENGTH = 1024
DEFAULT_NUM_STEPS = 50
DEFAULT_CFG_SCALE = 5.0
PROMPT_PAD_MULTIPLE = 16

MAX_RUNTIME_IMAGE_DIM = 8192
MAX_RUNTIME_IMAGE_TOKENS = 65536
MAX_RUNTIME_TEXT_SEQ_LEN = 32768

EXPECTED_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_INT32_MAX = (1 << 31) - 1
_FLOAT32_MAX = 3.4028234663852886e38


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_lone_surrogates(value: Any, *, context: str) -> None:
    if isinstance(value, str):
        for ch in value:
            if 0xD800 <= ord(ch) <= 0xDFFF:
                raise ValueError(f"{context} contains unpaired Unicode surrogate")
    elif isinstance(value, list):
        for item in value:
            _reject_lone_surrogates(item, context=context)
    elif isinstance(value, dict):
        for k, v in value.items():
            _reject_lone_surrogates(k, context=context)
            _reject_lone_surrogates(v, context=context)


def _f32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _reject_nonstandard_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric literal {token!r}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"JSON float literal overflows float64: {token!r}")
    return val


def parse_json_object_bytes(raw_bytes: bytes, context: str) -> dict[str, Any]:
    """Parse UTF-8 JSON bytes into a dict while rejecting raw NULs, NaN/Inf, duplicate keys, and surrogates."""
    if b"\x00" in raw_bytes:
        raise ValueError(f"{context} contains raw NUL byte")
    raw = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonstandard_constant,
        parse_float=_parse_finite_float,
    )
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must contain a JSON object")
    _reject_lone_surrogates(raw, context=context)
    return raw


_MAX_CONFINED_JSON_BYTES = 64 * 1024 * 1024


def open_confined_fd(root_dir: Path, rel_path: str | Path) -> int:
    """Open ``root_dir / rel_path`` descriptor-relatively with ``O_NOFOLLOW | O_NONBLOCK``.

    When ``root_dir`` lies inside a Hugging Face snapshot ``<repo>/snapshots/<rev>[/<component>]``,
    retains ``repo_fd`` from the initial open before descending into ``snapshots/<rev>`` so any
    leaf symlink ``../../[../]blobs/<name>`` is resolved against the exact same ``repo_fd``.
    """
    rel = PurePosixPath(os.fspath(rel_path))
    if rel.is_absolute() or not rel.parts or any(p in ("", ".", "..") for p in rel.parts):
        raise ValueError(f"unsafe relative checkpoint path {rel_path!r}")

    nonblock = getattr(os, "O_NONBLOCK", 0)
    # Resolve the caller-selected root once so symlinked snapshot aliases are classified properly,
    # while keeping descriptor-relative O_NOFOLLOW checks on all subdirectories and blob targets.
    root_real = Path(os.path.realpath(os.fspath(root_dir)))
    repo_fd: int | None = None
    expected_ups = 0

    if root_real.parent.name == "snapshots" and root_real.parent.parent.name.startswith("models--"):
        repo_dir = root_real.parent.parent
        snap_prefix: tuple[str, ...] = ("snapshots", root_real.name)
        expected_ups = (len(rel.parts) - 1) + 2
    elif (
        root_real.parent.parent.name == "snapshots"
        and root_real.parent.parent.parent.name.startswith("models--")
    ):
        repo_dir = root_real.parent.parent.parent
        snap_prefix = ("snapshots", root_real.parent.name, root_real.name)
        expected_ups = (len(rel.parts) - 1) + 3
    else:
        repo_dir = None
        snap_prefix = ()

    dir_fd: int | None = None
    try:
        if repo_dir is not None:
            repo_fd = os.open(os.fspath(repo_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            dir_fd = os.dup(repo_fd)
            walk_dirs = snap_prefix + rel.parts[:-1]
        else:
            dir_fd = os.open(os.fspath(root_real), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            walk_dirs = rel.parts[:-1]

        for seg in walk_dirs:
            next_fd = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd

        leaf = rel.parts[-1]
        try:
            fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | nonblock, dir_fd=dir_fd)
        except OSError as err:
            if err.errno != errno.ELOOP:
                if err.errno == errno.ENOENT:
                    raise FileNotFoundError(
                        f"CogView4 checkpoint is missing {root_dir / rel}"
                    ) from err
                raise ValueError(
                    f"CogView4 checkpoint path {root_dir / rel} cannot be opened safely"
                ) from err
            link_target = os.readlink(leaf, dir_fd=dir_fd)
            fd = _open_hf_blob_link(link_target, repo_fd=repo_fd, expected_ups=expected_ups)

        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise ValueError(f"CogView4 checkpoint path {root_dir / rel} is not a regular file")
        if nonblock:
            os.set_blocking(fd, True)
        return fd
    finally:
        if dir_fd is not None:
            os.close(dir_fd)
        if repo_fd is not None:
            os.close(repo_fd)


def _open_hf_blob_link(link_target: str, *, repo_fd: int | None, expected_ups: int) -> int:
    """Resolve a Hugging Face snapshot leaf symlink ``../../[../]blobs/<blob>`` via retained ``repo_fd``."""
    link_posix = PurePosixPath(link_target)
    if link_posix.is_absolute() or "\\" in link_target or repo_fd is None:
        raise ValueError(
            f"CogView4 checkpoint symlink {link_target!r} resolves outside allowed root"
        )

    parts = link_posix.parts
    if (
        len(parts) != expected_ups + 2
        or any(p != ".." for p in parts[:expected_ups])
        or parts[expected_ups] != "blobs"
        or parts[-1] in ("", ".", "..")
    ):
        raise ValueError("CogView4 checkpoint symlink resolves outside allowed root")

    nonblock = getattr(os, "O_NONBLOCK", 0)
    try:
        blobs_fd = os.open("blobs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=repo_fd)
    except OSError as err:
        raise ValueError("CogView4 HF blobs directory resolves outside allowed root") from err
    try:
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | nonblock, dir_fd=blobs_fd)
    except OSError as err:
        raise ValueError("CogView4 HF blob target resolves outside allowed root") from err
    finally:
        os.close(blobs_fd)


def read_confined_bytes(
    root_dir: Path, rel_path: str | Path, *, max_bytes: int = _MAX_CONFINED_JSON_BYTES
) -> bytes:
    """Read a size-bounded regular file confined under ``root_dir`` from a single verified descriptor."""
    fd = open_confined_fd(root_dir, rel_path)
    try:
        st_size = os.fstat(fd).st_size
        if st_size > max_bytes:
            raise ValueError(
                f"CogView4 checkpoint file {root_dir / rel_path} ({st_size} bytes) exceeds limit {max_bytes}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise ValueError(
                    f"CogView4 checkpoint file {root_dir / rel_path} exceeds limit {max_bytes}"
                )
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_json_object(path: Path, *, root_dir: Path | None = None) -> dict[str, Any]:
    """Read a JSON object from a descriptor-confined path without re-opening pathnames."""
    if root_dir is None:
        raw_bytes = read_confined_bytes(path.parent, path.name)
    else:
        rel = path.relative_to(root_dir)
        raw_bytes = read_confined_bytes(root_dir, rel)
    return parse_json_object_bytes(raw_bytes, str(path))


def require_bool(
    obj: dict[str, Any], key: str, *, context: str, default: bool | None = None
) -> bool:
    if key not in obj:
        if default is not None:
            return default
        raise ValueError(f"{context} is missing required boolean key {key!r}")
    value = obj[key]
    if not isinstance(value, bool):
        raise ValueError(f"{context}.{key} must be a boolean, got {type(value).__name__}")
    return value


def require_int(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    minimum: int = 0,
    maximum: int = _INT32_MAX,
    default: int | None = None,
) -> int:
    if key not in obj:
        if default is None:
            raise ValueError(f"{context} is missing required integer key {key!r}")
        value: Any = default
    else:
        value = obj[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context}.{key} must be an integer, got {type(value).__name__}")
    if value < minimum or value > maximum:
        raise ValueError(f"{context}.{key}={value} must be in [{minimum}, {maximum}]")
    return value


def require_float(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
    default: float | None = None,
) -> float:
    if key not in obj:
        if default is None:
            raise ValueError(f"{context} is missing required number key {key!r}")
        value: Any = default
    else:
        value = obj[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}.{key} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or abs(result) > _FLOAT32_MAX:
        raise ValueError(f"{context}.{key}={value!r} must be a finite float32")
    if strictly_positive:
        narrowed = struct.unpack("<f", struct.pack("<f", result))[0]
        if result <= 0.0 or not math.isfinite(narrowed) or narrowed <= 0.0:
            raise ValueError(f"{context}.{key}={result} must be > 0 in float32")
    if minimum is not None and result < minimum:
        raise ValueError(f"{context}.{key}={result} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{context}.{key}={result} must be <= {maximum}")
    return result


def require_str(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    non_empty: bool = True,
    default: str | None = None,
) -> str:
    if key not in obj:
        if default is not None:
            return default
        raise ValueError(f"{context} is missing required string key {key!r}")
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"{context}.{key} must be a string, got {type(value).__name__}")
    if non_empty and not value:
        raise ValueError(f"{context}.{key} must be non-empty")
    return value


def require_int_list(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    length: int | None = None,
    minimum: int = 1,
    default: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    if key not in obj:
        if default is not None:
            return default
        raise ValueError(f"{context} is missing required list key {key!r}")
    raw = obj[key]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{context}.{key} must be a non-empty list of integers")
    if length is not None and len(raw) != length:
        raise ValueError(f"{context}.{key} must have length {length}, got {len(raw)}")
    out: list[int] = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{context}.{key}[{index}] must be an integer")
        if item < minimum or item > _INT32_MAX:
            raise ValueError(f"{context}.{key}[{index}]={item} out of range")
        out.append(item)
    return tuple(out)


def _byte_level_alphabet() -> set[str]:
    """256 single-character strings of the ByteLevel byte-to-Unicode bijection (see NOTICE)."""
    chars: set[str] = set()
    extra = 0
    for byte in range(256):
        is_printable = (33 <= byte <= 126) or (161 <= byte <= 172) or (174 <= byte <= 255)
        if is_printable:
            chars.add(chr(byte))
        else:
            chars.add(chr(256 + extra))
            extra += 1
    return chars


_BYTE_LEVEL_CHARS = _byte_level_alphabet()


@dataclass(frozen=True)
class TextEncoderConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    attention_bias: bool
    pad_token_id: int

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def active_layers(self) -> int:
        # CogView4Pipeline selects GlmModel(output_hidden_states=True).hidden_states[-2],
        # which is the raw output of layer (num_hidden_layers - 2) prior to the final layer and norm.
        return self.num_hidden_layers - 1


@dataclass(frozen=True)
class DitConfig:
    patch_size: int
    in_channels: int
    out_channels: int
    num_layers: int
    num_attention_heads: int
    attention_head_dim: int
    text_embed_dim: int
    time_embed_dim: int
    condition_dim: int
    pos_embed_max_size: int
    sample_size: int
    rope_axes_dim: tuple[int, int]

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def pooled_projection_dim(self) -> int:
        return 3 * 2 * self.condition_dim


@dataclass(frozen=True)
class VaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    norm_num_groups: int
    force_upcast: bool
    scaling_factor: float
    shift_factor: float

    @property
    def spatial_scale(self) -> int:
        return 1 << (len(self.block_out_channels) - 1)


@dataclass(frozen=True)
class SchedulerConfig:
    num_train_timesteps: int
    base_image_seq_len: int
    max_image_seq_len: int
    base_shift: float
    max_shift: float
    shift: float
    use_dynamic_shifting: bool
    time_shift_type: str


@dataclass(frozen=True)
class TokenizerContract:
    total_vocab_size: int
    pad_token_id: int
    prefix_token_ids: tuple[int, ...]
    suffix_token_ids: tuple[int, ...]


@dataclass(frozen=True)
class Geometry:
    image_height: int
    image_width: int
    latent_height: int
    latent_width: int
    patch_height: int
    patch_width: int
    max_sequence_length: int
    max_padded_seq_len: int

    @property
    def image_seq_len(self) -> int:
        return self.patch_height * self.patch_width


def validate_model_index(raw: dict[str, Any]) -> None:
    if raw.get("_class_name") != "CogView4Pipeline":
        raise ValueError(f"unsupported pipeline class {raw.get('_class_name')!r}")
    expected = {
        "text_encoder": ["transformers", "GlmModel"],
        "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
        "transformer": ["diffusers", "CogView4Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    for key, spec in expected.items():
        if raw.get(key) != spec:
            raise ValueError(f"model_index.{key} must be {spec!r}, got {raw.get(key)!r}")


def parse_text_encoder_config(raw: dict[str, Any]) -> TextEncoderConfig:
    ctx = "text_encoder"
    if raw.get("model_type") != "glm":
        raise ValueError(f"{ctx}.model_type must be 'glm', got {raw.get('model_type')!r}")
    if "architectures" in raw:
        archs = raw["architectures"]
        if archs != ["GlmModel"]:
            raise ValueError(f"unsupported {ctx}.architectures: {archs!r}")
    hidden_act = require_str(raw, "hidden_act", context=ctx, default="silu")
    if hidden_act != "silu":
        raise ValueError(f"{ctx}.hidden_act must be 'silu', got {hidden_act!r}")
    if "tie_word_embeddings" in raw:
        _ = require_bool(raw, "tie_word_embeddings", context=ctx)
    if "attention_dropout" in raw:
        dropout = require_float(raw, "attention_dropout", context=ctx, minimum=0.0, maximum=1.0)
        if dropout != 0.0:
            raise ValueError(f"{ctx}.attention_dropout must be 0.0 for inference, got {dropout}")

    hidden_size = require_int(
        raw, "hidden_size", context=ctx, minimum=2, maximum=32768, default=4096
    )
    intermediate_size = require_int(raw, "intermediate_size", context=ctx, minimum=1, default=13696)
    num_layers = require_int(
        raw, "num_hidden_layers", context=ctx, minimum=2, maximum=256, default=40
    )
    num_heads = require_int(
        raw, "num_attention_heads", context=ctx, minimum=1, maximum=256, default=32
    )
    num_kv_heads = require_int(
        raw, "num_key_value_heads", context=ctx, minimum=1, maximum=num_heads, default=2
    )
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"{ctx}.num_attention_heads must be divisible by num_key_value_heads")

    # Transformers 5.2.0 GlmConfig defaults head_dim to 128 unconditionally when omitted.
    head_dim = require_int(raw, "head_dim", context=ctx, minimum=2, maximum=1024, default=128)
    if head_dim < 2 or head_dim > 1024 or head_dim % 2 != 0:
        raise ValueError(f"{ctx} head_dim={head_dim} must be even and in [2, 1024]")

    if "rope_scaling" in raw and raw["rope_scaling"] is not None:
        raise ValueError(f"{ctx}.rope_scaling is not supported")

    rope_params = raw.get("rope_parameters")
    if rope_params is not None:
        if not isinstance(rope_params, dict):
            raise ValueError(f"{ctx}.rope_parameters must be an object")
        has_rt = "rope_type" in rope_params
        has_legacy = "type" in rope_params
        if has_rt and has_legacy:
            rt_a = require_str(rope_params, "rope_type", context=f"{ctx}.rope_parameters")
            rt_b = require_str(rope_params, "type", context=f"{ctx}.rope_parameters")
            if rt_a != rt_b:
                raise ValueError(f"{ctx}.rope_parameters.rope_type disagrees with legacy type")
            rope_type = rt_a
        elif has_legacy:
            rope_type = require_str(rope_params, "type", context=f"{ctx}.rope_parameters")
        else:
            rope_type = require_str(
                rope_params, "rope_type", context=f"{ctx}.rope_parameters", default="default"
            )
        if rope_type != "default":
            raise ValueError(f"unsupported {ctx} rope_type {rope_type!r}")
        rope_theta = require_float(
            rope_params,
            "rope_theta",
            context=f"{ctx}.rope_parameters",
            strictly_positive=True,
            default=10000.0,
        )
        partial_rotary = require_float(
            rope_params,
            "partial_rotary_factor",
            context=f"{ctx}.rope_parameters",
            minimum=0.0,
            maximum=1.0,
            strictly_positive=True,
            default=0.5,
        )
        if "rope_theta" in raw:
            top_theta = require_float(raw, "rope_theta", context=ctx, strictly_positive=True)
            if top_theta != rope_theta:
                raise ValueError(f"{ctx}.rope_theta disagrees with rope_parameters.rope_theta")
        if "partial_rotary_factor" in raw:
            top_pr = require_float(
                raw,
                "partial_rotary_factor",
                context=ctx,
                minimum=0.0,
                maximum=1.0,
                strictly_positive=True,
            )
            if top_pr != partial_rotary:
                raise ValueError(
                    f"{ctx}.partial_rotary_factor disagrees with rope_parameters.partial_rotary_factor"
                )
    else:
        rope_theta = require_float(
            raw, "rope_theta", context=ctx, strictly_positive=True, default=10000.0
        )
        partial_rotary = require_float(
            raw,
            "partial_rotary_factor",
            context=ctx,
            minimum=0.0,
            maximum=1.0,
            strictly_positive=True,
            default=0.5,
        )

    rotary_dim = int(head_dim * partial_rotary)
    if (
        rotary_dim < 2
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or rotary_dim != head_dim * partial_rotary
    ):
        raise ValueError(f"invalid partial_rotary_factor={partial_rotary} for head_dim={head_dim}")

    theta_f32 = _f32(rope_theta)
    if not math.isfinite(theta_f32) or theta_f32 <= 0.0:
        raise ValueError(f"rope_theta={rope_theta} underflows or is non-finite in float32")
    max_pos_embed = require_int(
        raw, "max_position_embeddings", context=ctx, minimum=16, default=131072
    )
    rot_f32 = _f32(float(rotary_dim))
    last_pos_f32 = _f32(float(max_pos_embed - 1))
    for idx in range(rotary_dim // 2):
        exp_f32 = _f32(_f32(float(2 * idx)) / rot_f32)
        try:
            denom_f32 = _f32(float(theta_f32) ** float(exp_f32))
        except OverflowError:
            denom_f32 = math.inf
        if not math.isfinite(denom_f32) or denom_f32 <= 0.0:
            raise ValueError(
                f"rope_theta={rope_theta} overflows or underflows denominator at dim {idx}"
            )
        inv_f32 = _f32(1.0 / denom_f32)
        last_angle_f32 = _f32(last_pos_f32 * inv_f32)
        if not math.isfinite(inv_f32) or inv_f32 <= 0.0 or not math.isfinite(last_angle_f32):
            raise ValueError(
                f"rope_theta={rope_theta} produces non-finite rotary frequency at dim {idx}"
            )

    attention_bias = require_bool(raw, "attention_bias", context=ctx, default=True)
    rms_norm_eps = require_float(
        raw, "rms_norm_eps", context=ctx, strictly_positive=True, default=1.5625e-7
    )
    vocab_size = require_int(
        raw, "vocab_size", context=ctx, minimum=256, maximum=2_000_000, default=151552
    )
    pad_token_id = require_int(
        raw,
        "pad_token_id",
        context=ctx,
        minimum=0,
        maximum=vocab_size - 1,
        default=151329 if vocab_size > 151329 else None,
    )

    if "eos_token_id" in raw:
        eos_val = raw["eos_token_id"]
        if isinstance(eos_val, list):
            if not eos_val:
                raise ValueError(f"{ctx}.eos_token_id list must be non-empty")
            for idx, item in enumerate(eos_val):
                if (
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or not (0 <= item < vocab_size)
                ):
                    raise ValueError(
                        f"{ctx}.eos_token_id[{idx}]={item!r} out of [0, {vocab_size - 1}]"
                    )
        else:
            _ = require_int(raw, "eos_token_id", context=ctx, minimum=0, maximum=vocab_size - 1)

    return TextEncoderConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=max_pos_embed,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary,
        attention_bias=attention_bias,
        pad_token_id=pad_token_id,
    )


def parse_dit_config(raw: dict[str, Any]) -> DitConfig:
    ctx = "transformer"
    if raw.get("_class_name") != "CogView4Transformer2DModel":
        raise ValueError(
            f"{ctx}._class_name must be 'CogView4Transformer2DModel', got {raw.get('_class_name')!r}"
        )
    patch_size = require_int(raw, "patch_size", context=ctx, minimum=1, maximum=16, default=2)
    in_channels = require_int(raw, "in_channels", context=ctx, minimum=1, maximum=1024, default=16)
    out_channels = require_int(
        raw, "out_channels", context=ctx, minimum=1, maximum=1024, default=16
    )
    num_layers = require_int(raw, "num_layers", context=ctx, minimum=1, maximum=256, default=30)
    head_dim = require_int(
        raw, "attention_head_dim", context=ctx, minimum=4, maximum=1024, default=40
    )
    if head_dim % 4 != 0:
        raise ValueError(f"{ctx}.attention_head_dim={head_dim} must be divisible by 4 for 2D RoPE")
    num_heads = require_int(
        raw, "num_attention_heads", context=ctx, minimum=1, maximum=256, default=64
    )
    text_embed_dim = require_int(
        raw, "text_embed_dim", context=ctx, minimum=1, maximum=32768, default=4096
    )
    time_embed_dim = require_int(
        raw, "time_embed_dim", context=ctx, minimum=2, maximum=16384, default=512
    )
    if time_embed_dim % 2 != 0:
        raise ValueError(f"{ctx}.time_embed_dim={time_embed_dim} must be even")
    condition_dim = require_int(
        raw, "condition_dim", context=ctx, minimum=2, maximum=16384, default=256
    )
    if condition_dim % 2 != 0:
        raise ValueError(f"{ctx}.condition_dim={condition_dim} must be even")
    pos_embed_max_size = require_int(
        raw, "pos_embed_max_size", context=ctx, minimum=1, maximum=4096, default=128
    )
    sample_size = require_int(raw, "sample_size", context=ctx, minimum=2, maximum=4096, default=128)
    rope_axes = require_int_list(
        raw, "rope_axes_dim", context=ctx, length=2, minimum=1, default=(256, 256)
    )
    inner_dim = num_heads * head_dim
    if inner_dim % 2 != 0 or inner_dim > 32768:
        raise ValueError(f"{ctx} inner_dim={inner_dim} must be even and <= 32768")

    return DitConfig(
        patch_size=patch_size,
        in_channels=in_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        num_attention_heads=num_heads,
        attention_head_dim=head_dim,
        text_embed_dim=text_embed_dim,
        time_embed_dim=time_embed_dim,
        condition_dim=condition_dim,
        pos_embed_max_size=pos_embed_max_size,
        sample_size=sample_size,
        rope_axes_dim=(rope_axes[0], rope_axes[1]),
    )


def parse_vae_config(raw: dict[str, Any]) -> VaeConfig:
    ctx = "vae"
    if raw.get("_class_name") != "AutoencoderKL":
        raise ValueError(
            f"{ctx}._class_name must be 'AutoencoderKL', got {raw.get('_class_name')!r}"
        )
    act_fn = require_str(raw, "act_fn", context=ctx, default="silu")
    if act_fn != "silu":
        raise ValueError(f"{ctx}.act_fn must be 'silu', got {act_fn!r}")
    in_channels = require_int(raw, "in_channels", context=ctx, minimum=3, maximum=3, default=3)
    out_channels = require_int(raw, "out_channels", context=ctx, minimum=3, maximum=3, default=3)
    latent_channels = require_int(
        raw, "latent_channels", context=ctx, minimum=1, maximum=256, default=4
    )
    block_out_channels = require_int_list(
        raw, "block_out_channels", context=ctx, minimum=1, default=(64,)
    )
    if len(block_out_channels) > 7:
        raise ValueError(
            f"{ctx}.block_out_channels length {len(block_out_channels)} exceeds runtime spatial_scale limit 64"
        )
    # AutoencoderKL defaults up_block_types to ("UpDecoderBlock2D",) when omitted.
    up_types = raw.get("up_block_types", ["UpDecoderBlock2D"])
    if not isinstance(up_types, (list, tuple)) or list(up_types) != ["UpDecoderBlock2D"] * len(
        block_out_channels
    ):
        raise ValueError(f"unsupported {ctx}.up_block_types: {up_types!r}")
    layers_per_block = require_int(
        raw, "layers_per_block", context=ctx, minimum=1, maximum=16, default=1
    )
    norm_num_groups = require_int(
        raw, "norm_num_groups", context=ctx, minimum=1, maximum=1024, default=32
    )
    for ch in block_out_channels:
        if ch % norm_num_groups != 0:
            raise ValueError(
                f"{ctx}.block_out_channels entry {ch} is not divisible by norm_num_groups={norm_num_groups}"
            )
    mid_attn = require_bool(raw, "mid_block_add_attention", context=ctx, default=True)
    if mid_attn:
        raise ValueError(f"{ctx}.mid_block_add_attention=True is not supported by CogView4 VAE")
    use_post_quant = require_bool(raw, "use_post_quant_conv", context=ctx, default=True)
    if use_post_quant:
        raise ValueError(f"{ctx}.use_post_quant_conv=True is not supported by CogView4 VAE")
    if "use_quant_conv" in raw:
        _ = require_bool(raw, "use_quant_conv", context=ctx)
    force_upcast = require_bool(raw, "force_upcast", context=ctx, default=True)

    for null_key in ("latents_mean", "latents_std"):
        if null_key in raw and raw[null_key] is not None:
            raise ValueError(f"{ctx}.{null_key} must be null for CogView4Pipeline")

    scaling_factor = require_float(
        raw, "scaling_factor", context=ctx, strictly_positive=True, default=0.18215
    )
    inv_scale_f32 = _f32(1.0 / _f32(scaling_factor))
    if not math.isfinite(inv_scale_f32) or inv_scale_f32 <= 0.0:
        raise ValueError(
            f"{ctx}.scaling_factor={scaling_factor} produces non-finite float32 reciprocal"
        )
    if "shift_factor" not in raw or raw["shift_factor"] is None:
        shift_factor = 0.0
    else:
        shift_factor = require_float(raw, "shift_factor", context=ctx)
    if shift_factor != 0.0:
        raise ValueError(
            f"{ctx}.shift_factor must be 0.0 or null for CogView4Pipeline, got {shift_factor}"
        )

    return VaeConfig(
        in_channels=in_channels,
        out_channels=out_channels,
        latent_channels=latent_channels,
        block_out_channels=block_out_channels,
        layers_per_block=layers_per_block,
        norm_num_groups=norm_num_groups,
        force_upcast=force_upcast,
        scaling_factor=scaling_factor,
        shift_factor=shift_factor,
    )


def parse_scheduler_config(raw: dict[str, Any]) -> SchedulerConfig:
    ctx = "scheduler"
    if raw.get("_class_name") != "FlowMatchEulerDiscreteScheduler":
        raise ValueError(
            f"{ctx}._class_name must be 'FlowMatchEulerDiscreteScheduler', got {raw.get('_class_name')!r}"
        )
    num_train_timesteps = require_int(
        raw, "num_train_timesteps", context=ctx, minimum=2, maximum=100000, default=1000
    )
    base_seq = require_int(
        raw, "base_image_seq_len", context=ctx, minimum=1, maximum=1_048_576, default=256
    )
    max_seq = require_int(raw, "max_image_seq_len", context=ctx, minimum=base_seq, default=4096)
    base_shift = require_float(raw, "base_shift", context=ctx, strictly_positive=True, default=0.5)
    max_shift = require_float(raw, "max_shift", context=ctx, minimum=0.0, default=1.15)
    shift = require_float(raw, "shift", context=ctx, strictly_positive=True, default=1.0)
    use_dynamic = require_bool(raw, "use_dynamic_shifting", context=ctx, default=False)
    if not use_dynamic:
        raise ValueError(f"{ctx}.use_dynamic_shifting must be true for CogView4")
    time_shift_type = require_str(raw, "time_shift_type", context=ctx, default="exponential")
    if time_shift_type != "linear":
        raise ValueError(f"{ctx}.time_shift_type must be 'linear', got {time_shift_type!r}")

    for false_key in (
        "invert_sigmas",
        "use_beta_sigmas",
        "use_exponential_sigmas",
        "use_karras_sigmas",
        "stochastic_sampling",
    ):
        if require_bool(raw, false_key, context=ctx, default=False):
            raise ValueError(f"{ctx}.{false_key}=true is not supported")
    if "shift_terminal" in raw and raw["shift_terminal"] is not None:
        raise ValueError(f"{ctx}.shift_terminal must be null")

    return SchedulerConfig(
        num_train_timesteps=num_train_timesteps,
        base_image_seq_len=base_seq,
        max_image_seq_len=max_seq,
        base_shift=base_shift,
        max_shift=max_shift,
        shift=shift,
        use_dynamic_shifting=use_dynamic,
        time_shift_type=time_shift_type,
    )


def _parse_template_processing(
    step: dict[str, Any], all_tokens: dict[str, int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ctx = "tokenizer.post_processor.TemplateProcessing"
    single = step.get("single")
    if not isinstance(single, list) or not single:
        raise ValueError(f"{ctx}.single must be a non-empty list")
    special_map = step.get("special_tokens")
    if not isinstance(special_map, dict):
        raise ValueError(f"{ctx}.special_tokens must be an object")

    validated_special: dict[str, tuple[int, ...]] = {}
    for sp_key, sp_entry in special_map.items():
        if not isinstance(sp_entry, dict):
            raise ValueError(f"{ctx}.special_tokens[{sp_key!r}] must be an object")
        entry_id = require_str(sp_entry, "id", context=f"{ctx}.special_tokens[{sp_key!r}]")
        if entry_id != sp_key:
            raise ValueError(f"{ctx}.special_tokens[{sp_key!r}].id={entry_id!r} mismatch")
        ids = require_int_list(
            sp_entry, "ids", context=f"{ctx}.special_tokens[{sp_key!r}]", minimum=0
        )
        toks = sp_entry.get("tokens")
        if not isinstance(toks, list) or len(toks) != len(ids):
            raise ValueError(f"{ctx}.special_tokens[{sp_key!r}].tokens must match ids length")
        for tok_str, tok_id in zip(toks, ids):
            if not isinstance(tok_str, str) or all_tokens.get(tok_str) != tok_id:
                raise ValueError(
                    f"{ctx}.special_tokens[{sp_key!r}] token {tok_str!r}={tok_id} disagrees with vocabulary"
                )
        validated_special[sp_key] = ids

    prefix: list[int] = []
    suffix: list[int] = []
    saw_seq = False
    for index, item in enumerate(single):
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"{ctx}.single[{index}] must be a single-operation object")
        if "SpecialToken" in item:
            payload = item["SpecialToken"]
            if not isinstance(payload, dict):
                raise ValueError(f"{ctx}.single[{index}].SpecialToken must be an object")
            sp_id = require_str(payload, "id", context=f"{ctx}.single[{index}].SpecialToken")
            _ = require_int(
                payload,
                "type_id",
                context=f"{ctx}.single[{index}].SpecialToken",
                minimum=0,
                maximum=65535,
            )
            if sp_id not in validated_special:
                raise ValueError(
                    f"{ctx}.single[{index}] references undeclared special token {sp_id!r}"
                )
            dst_side = suffix if saw_seq else prefix
            to_add = validated_special[sp_id]
            if len(dst_side) + len(to_add) > 64:
                raise ValueError(
                    f"{ctx} prefix/suffix special token count exceeds runtime limit 64"
                )
            dst_side.extend(to_add)
        elif "Sequence" in item:
            if saw_seq:
                raise ValueError(f"{ctx}.single contains multiple Sequence items")
            payload = item["Sequence"]
            if not isinstance(payload, dict):
                raise ValueError(f"{ctx}.single[{index}].Sequence must be an object")
            seq_id = require_str(payload, "id", context=f"{ctx}.single[{index}].Sequence")
            if seq_id != "A":
                raise ValueError(f"{ctx}.single[{index}].Sequence.id must be 'A', got {seq_id!r}")
            _ = require_int(
                payload,
                "type_id",
                context=f"{ctx}.single[{index}].Sequence",
                minimum=0,
                maximum=65535,
            )
            saw_seq = True
        else:
            raise ValueError(
                f"{ctx}.single[{index}] has unsupported operation {list(item.keys())!r}"
            )

    if not saw_seq:
        raise ValueError(f"{ctx}.single is missing Sequence('A')")
    if len(prefix) > 64 or len(suffix) > 64:
        raise ValueError(f"{ctx} prefix/suffix special token count exceeds runtime limit 64")
    return tuple(prefix), tuple(suffix)


def validate_tokenizer_json(
    raw: dict[str, Any], vocab_limit: int
) -> tuple[dict[str, int], tuple[int, ...], tuple[int, ...]]:
    """Validate GLM ByteLevel BPE ``tokenizer.json`` and return ``(token_to_id, prefix_ids, suffix_ids)``."""
    ctx = "tokenizer.json"
    if vocab_limit <= 0:
        raise ValueError("vocab_limit must be positive")
    if raw.get("version") != "1.0":
        raise ValueError(f"{ctx} version must be '1.0', got {raw.get('version')!r}")
    if raw.get("normalizer") is not None:
        raise ValueError(f"{ctx} must not define a normalizer")
    if raw.get("truncation") is not None:
        raise ValueError(f"{ctx} must not bake fixed truncation")
    if raw.get("padding") is not None:
        raise ValueError(f"{ctx} must not bake fixed padding")

    pre = raw.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise ValueError(f"{ctx} pre_tokenizer must be a Sequence")
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError(f"{ctx} pre_tokenizer must have exactly [Split, ByteLevel]")
    split_step, byte_step = steps[0], steps[1]
    if (
        not isinstance(split_step, dict)
        or split_step.get("type") != "Split"
        or not isinstance(split_step.get("pattern"), dict)
        or split_step["pattern"].get("Regex") != EXPECTED_SPLIT_PATTERN
        or split_step.get("behavior") != "Isolated"
        or split_step.get("invert") is not False
    ):
        raise ValueError(f"{ctx} Split pre_tokenizer does not match expected pattern")
    if (
        not isinstance(byte_step, dict)
        or byte_step.get("type") != "ByteLevel"
        or byte_step.get("add_prefix_space") is not False
        or byte_step.get("use_regex") is not False
    ):
        raise ValueError(f"{ctx} ByteLevel pre_tokenizer has unsupported options")

    model = raw.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError(f"{ctx} model must be BPE")
    for null_key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"):
        if model.get(null_key) is not None:
            raise ValueError(f"{ctx} BPE {null_key} must be null")
    for false_key in ("fuse_unk", "byte_fallback"):
        if model.get(false_key) is not False:
            raise ValueError(f"{ctx} BPE {false_key} must be false")
    if not isinstance(model.get("ignore_merges"), bool):
        raise ValueError(f"{ctx} BPE ignore_merges must be a boolean")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{ctx} BPE vocab must be a non-empty object")
    base_vocab: dict[str, int] = {}
    all_tokens: dict[str, int] = {}
    seen_ids: set[int] = set()
    max_base_id = -1
    for tok, raw_id in vocab.items():
        if not isinstance(tok, str) or not tok:
            raise ValueError(f"{ctx} BPE vocab contains empty token")
        if (
            isinstance(raw_id, bool)
            or not isinstance(raw_id, int)
            or not (0 <= raw_id < vocab_limit)
        ):
            raise ValueError(
                f"{ctx} BPE vocab token {tok!r} id {raw_id!r} out of [0, {vocab_limit - 1}]"
            )
        if raw_id in seen_ids:
            raise ValueError(f"{ctx} BPE vocab contains duplicate id {raw_id}")
        seen_ids.add(raw_id)
        base_vocab[tok] = raw_id
        all_tokens[tok] = raw_id
        if raw_id > max_base_id:
            max_base_id = raw_id
    if max_base_id + 1 != len(base_vocab):
        raise ValueError(f"{ctx} BPE base vocab ids must be contiguous from 0")
    if not _BYTE_LEVEL_CHARS.issubset(base_vocab.keys()):
        raise ValueError(f"{ctx} BPE vocab is missing required ByteLevel byte tokens")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError(f"{ctx} BPE merges must be a list")
    saw_str = False
    saw_pair = False
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            saw_str = True
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"{ctx} invalid string merge rule {entry!r}")
            left, right = parts
        elif (
            isinstance(entry, list)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str)
            and entry[0]
            and entry[1]
        ):
            saw_pair = True
            left, right = entry[0], entry[1]
        else:
            raise ValueError(f"{ctx} invalid merge rule {entry!r}")
        if saw_str and saw_pair:
            raise ValueError(f"{ctx} BPE merges must not mix string and pair formats")
        if left not in base_vocab or right not in base_vocab or (left + right) not in base_vocab:
            raise ValueError(
                f"{ctx} BPE merge ({left!r}, {right!r}) references token outside base vocab"
            )

    added = raw.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError(f"{ctx} added_tokens must be a list")
    seen_added_contents: set[str] = set()
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} added_tokens entry must be an object")
        content = require_str(entry, "content", context=f"{ctx}.added_tokens")
        if content in seen_added_contents:
            raise ValueError(f"{ctx} duplicate added token content {content!r}")
        seen_added_contents.add(content)
        tok_id = require_int(
            entry, "id", context=f"{ctx}.added_tokens", minimum=0, maximum=vocab_limit - 1
        )
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if require_bool(entry, flag, context=f"{ctx}.added_tokens") is not False:
                raise ValueError(f"{ctx} added token {content!r} flag {flag} must be false")
        _ = require_bool(entry, "special", context=f"{ctx}.added_tokens")
        if content in all_tokens:
            if all_tokens[content] != tok_id:
                raise ValueError(f"{ctx} added token {content!r} id conflicts with base vocab")
        else:
            if tok_id in seen_ids:
                raise ValueError(f"{ctx} added token {content!r} duplicates existing id {tok_id}")
            seen_ids.add(tok_id)
            all_tokens[content] = tok_id

    if max(seen_ids) + 1 != len(seen_ids):
        raise ValueError(f"{ctx} combined tokenizer ids must be contiguous from 0")

    prefix_ids: tuple[int, ...] = ()
    suffix_ids: tuple[int, ...] = ()
    pp = raw.get("post_processor")
    if pp is not None:
        if not isinstance(pp, dict):
            raise ValueError(f"{ctx} post_processor must be an object")
        pp_type = pp.get("type")
        if pp_type == "ByteLevel":
            pass
        elif pp_type == "TemplateProcessing":
            prefix_ids, suffix_ids = _parse_template_processing(pp, all_tokens)
        elif pp_type == "Sequence":
            procs = pp.get("processors")
            if not isinstance(procs, list) or not procs:
                raise ValueError(f"{ctx} post_processor Sequence must have non-empty processors")
            saw_tp = False
            for proc in procs:
                if not isinstance(proc, dict):
                    raise ValueError(f"{ctx} post_processor step must be an object")
                ptype = proc.get("type")
                if ptype == "ByteLevel":
                    continue
                if ptype == "TemplateProcessing":
                    if saw_tp:
                        raise ValueError(
                            f"{ctx} post_processor Sequence has multiple TemplateProcessing steps"
                        )
                    prefix_ids, suffix_ids = _parse_template_processing(proc, all_tokens)
                    saw_tp = True
                else:
                    raise ValueError(f"{ctx} unsupported post_processor step {ptype!r}")
        else:
            raise ValueError(f"{ctx} unsupported post_processor {pp_type!r}")

    return all_tokens, prefix_ids, suffix_ids


def _validate_special_token_ref(
    entry: Any, added_tokens: dict[str, tuple[int, bool]], *, context: str
) -> str:
    if isinstance(entry, str):
        if not entry:
            raise ValueError(f"{context} must be non-empty")
        content = entry
    elif isinstance(entry, dict):
        content = require_str(entry, "content", context=context)
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if flag in entry and require_bool(entry, flag, context=context) is not False:
                raise ValueError(f"{context}.{flag} must be false")
        if "special" in entry:
            sp = require_bool(entry, "special", context=context)
            if content in added_tokens and added_tokens[content][1] != sp:
                raise ValueError(f"{context}.special disagrees with tokenizer.json")
    else:
        raise ValueError(f"{context} must be a string or AddedToken object")
    if content not in added_tokens:
        raise ValueError(
            f"{context} declares token {content!r} absent from tokenizer.json added_tokens"
        )
    return content


_CANONICAL_UINT_RE = re.compile(r"0|[1-9][0-9]*\Z")


def _validate_tokenizer_sidecar(
    cfg_obj: dict[str, Any], added_tokens: dict[str, tuple[int, bool]], *, context: str
) -> None:
    for false_flag in ("do_lower_case", "remove_space"):
        if false_flag in cfg_obj:
            if require_bool(cfg_obj, false_flag, context=context) is not False:
                raise ValueError(f"{context}.{false_flag} must be false")
    decoder = cfg_obj.get("added_tokens_decoder")
    if decoder is not None:
        if not isinstance(decoder, dict):
            raise ValueError(f"{context}.added_tokens_decoder must be an object")
        for raw_id, entry in decoder.items():
            if not isinstance(raw_id, str) or _CANONICAL_UINT_RE.fullmatch(raw_id) is None:
                raise ValueError(
                    f"{context}.added_tokens_decoder key {raw_id!r} must be canonical ASCII decimal"
                )
            tid = int(raw_id)
            if tid > _INT32_MAX:
                raise ValueError(f"{context}.added_tokens_decoder key {raw_id!r} exceeds int32")
            content = _validate_special_token_ref(
                entry, added_tokens, context=f"{context}.added_tokens_decoder[{raw_id}]"
            )
            if added_tokens[content][0] != tid:
                raise ValueError(
                    f"{context}.added_tokens_decoder[{raw_id}] id disagrees with tokenizer.json"
                )
    add_sp = cfg_obj.get("additional_special_tokens")
    if add_sp is not None:
        if not isinstance(add_sp, list):
            raise ValueError(f"{context}.additional_special_tokens must be a list")
        for idx, item in enumerate(add_sp):
            _validate_special_token_ref(
                item, added_tokens, context=f"{context}.additional_special_tokens[{idx}]"
            )
    extra_sp = cfg_obj.get("extra_special_tokens")
    if extra_sp is not None:
        if not isinstance(extra_sp, dict):
            raise ValueError(f"{context}.extra_special_tokens must be an object")
        for k, item in extra_sp.items():
            if item is not None:
                _validate_special_token_ref(
                    item, added_tokens, context=f"{context}.extra_special_tokens.{k}"
                )
    for role in (
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "pad_token",
    ):
        val = cfg_obj.get(role)
        if val is not None:
            _validate_special_token_ref(val, added_tokens, context=f"{context}.{role}")


def validate_tokenizer_dir(
    tokenizer_dir: Path,
    text_config: TextEncoderConfig,
    *,
    root_dir: Path | None = None,
) -> tuple[bytes, TokenizerContract]:
    base = tokenizer_dir if root_dir is None else root_dir
    prefix = Path() if root_dir is None else tokenizer_dir.relative_to(root_dir)
    tok_bytes = read_confined_bytes(base, prefix / "tokenizer.json")
    tok_raw = parse_json_object_bytes(tok_bytes, str(tokenizer_dir / "tokenizer.json"))
    all_tokens, prefix_ids, suffix_ids = validate_tokenizer_json(tok_raw, text_config.vocab_size)
    added_map: dict[str, tuple[int, bool]] = {
        entry["content"]: (int(entry["id"]), bool(entry["special"]))
        for entry in tok_raw["added_tokens"]
    }

    tok_cfg = load_json_object(tokenizer_dir / "tokenizer_config.json", root_dir=base)
    if "padding_side" in tok_cfg:
        pad_side = require_str(tok_cfg, "padding_side", context="tokenizer_config.json")
        if pad_side != "left":
            raise ValueError(f"tokenizer_config.json padding_side must be 'left', got {pad_side!r}")
    if "truncation_side" in tok_cfg:
        trunc_side = require_str(tok_cfg, "truncation_side", context="tokenizer_config.json")
        if trunc_side != "right":
            raise ValueError(
                f"tokenizer_config.json truncation_side={trunc_side!r} is not supported (expected 'right')"
            )
    split_special = require_bool(
        tok_cfg, "split_special_tokens", context="tokenizer_config.json", default=False
    )
    if split_special:
        raise ValueError("tokenizer_config.json split_special_tokens=True is not supported")
    _validate_tokenizer_sidecar(tok_cfg, added_map, context="tokenizer_config.json")

    sp_map_path = tokenizer_dir / "special_tokens_map.json"
    try:
        sp_bytes = read_confined_bytes(base, prefix / "special_tokens_map.json")
    except FileNotFoundError:
        sp_bytes = None
    if sp_bytes is not None:
        sp_map = parse_json_object_bytes(sp_bytes, str(sp_map_path))
        _validate_tokenizer_sidecar(sp_map, added_map, context="special_tokens_map.json")
        for role in (
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "cls_token",
            "mask_token",
            "pad_token",
        ):
            if (
                role in sp_map
                and sp_map[role] is not None
                and role in tok_cfg
                and tok_cfg[role] is not None
            ):
                c_sp = _validate_special_token_ref(
                    sp_map[role], added_map, context=f"special_tokens_map.json.{role}"
                )
                c_tc = _validate_special_token_ref(
                    tok_cfg[role], added_map, context=f"tokenizer_config.json.{role}"
                )
                if c_sp != c_tc:
                    raise ValueError(
                        f"special_tokens_map.json.{role} ({c_sp!r}) disagrees with tokenizer_config.json ({c_tc!r})"
                    )

    pad_str = _validate_special_token_ref(
        tok_cfg.get("pad_token"), added_map, context="tokenizer_config.json.pad_token"
    )
    if all_tokens.get(pad_str) != text_config.pad_token_id:
        raise ValueError(
            f"tokenizer pad_token {pad_str!r} ({all_tokens.get(pad_str)}) != "
            f"text_encoder.pad_token_id ({text_config.pad_token_id})"
        )

    contract = TokenizerContract(
        total_vocab_size=len(all_tokens),
        pad_token_id=text_config.pad_token_id,
        prefix_token_ids=prefix_ids,
        suffix_token_ids=suffix_ids,
    )
    return tok_bytes, contract


def resolve_geometry(
    image_height: int | None,
    image_width: int | None,
    max_sequence_length: int | None,
    *,
    dit_config: DitConfig,
    vae_scale: int,
    text_max_pos: int,
    template_fixed_tokens: int,
) -> Geometry:
    default_dim = dit_config.sample_size * vae_scale
    h = default_dim if image_height is None else image_height
    w = default_dim if image_width is None else image_width
    max_seq = DEFAULT_MAX_SEQUENCE_LENGTH if max_sequence_length is None else max_sequence_length

    for name, val in (
        ("image_height", h),
        ("image_width", w),
        ("max_sequence_length", max_seq),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name} must be an integer, got {type(val).__name__}")

    stride = vae_scale * dit_config.patch_size
    min_dim = max(16, stride)
    max_patch_h = min(dit_config.pos_embed_max_size, dit_config.rope_axes_dim[0])
    max_patch_w = min(dit_config.pos_embed_max_size, dit_config.rope_axes_dim[1])
    max_h = min(MAX_RUNTIME_IMAGE_DIM, 4096 * vae_scale, max_patch_h * stride)
    max_w = min(MAX_RUNTIME_IMAGE_DIM, 4096 * vae_scale, max_patch_w * stride)

    if h < min_dim or h > max_h or h % stride != 0:
        raise ValueError(
            f"image_height={h} must be divisible by {stride} and in [{min_dim}, {max_h}]"
        )
    if w < min_dim or w > max_w or w % stride != 0:
        raise ValueError(
            f"image_width={w} must be divisible by {stride} and in [{min_dim}, {max_w}]"
        )

    min_seq = max(1, template_fixed_tokens)
    max_allowed_seq = min(MAX_RUNTIME_TEXT_SEQ_LEN, text_max_pos)
    if max_seq < min_seq or max_seq > max_allowed_seq:
        raise ValueError(f"max_sequence_length={max_seq} must be in [{min_seq}, {max_allowed_seq}]")
    max_padded = ((max_seq + PROMPT_PAD_MULTIPLE - 1) // PROMPT_PAD_MULTIPLE) * PROMPT_PAD_MULTIPLE
    if max_padded > text_max_pos:
        raise ValueError(
            f"left-padded sequence length {max_padded} exceeds text_encoder.max_position_embeddings={text_max_pos}"
        )

    latent_h = h // vae_scale
    latent_w = w // vae_scale
    patch_h = latent_h // dit_config.patch_size
    patch_w = latent_w // dit_config.patch_size
    if patch_h * patch_w > MAX_RUNTIME_IMAGE_TOKENS:
        raise ValueError(
            f"image patch token count {patch_h * patch_w} exceeds runtime limit {MAX_RUNTIME_IMAGE_TOKENS}"
        )

    return Geometry(
        image_height=h,
        image_width=w,
        latent_height=latent_h,
        latent_width=latent_w,
        patch_height=patch_h,
        patch_width=patch_w,
        max_sequence_length=max_seq,
        max_padded_seq_len=max_padded,
    )


def compute_t2i_schedule(
    num_steps: int,
    image_seq_len: int,
    sched: SchedulerConfig,
) -> tuple[list[float], list[float]]:
    """Exact CogView4Pipeline + FlowMatchEulerDiscreteScheduler linear-shift schedule."""
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise ValueError("num_steps must be an integer")
    if num_steps < 1 or num_steps > sched.num_train_timesteps:
        raise ValueError(f"num_steps={num_steps} must be in [1, {sched.num_train_timesteps}]")
    if image_seq_len <= 0:
        raise ValueError(f"image_seq_len={image_seq_len} must be positive")

    t_max = float(sched.num_train_timesteps)
    t_max_f32 = _f32(t_max)
    mu = (
        math.sqrt(float(image_seq_len) / float(sched.base_image_seq_len)) * sched.max_shift
        + sched.base_shift
    )
    mu_f32 = _f32(mu)

    timesteps: list[float] = []
    sigmas: list[float] = []
    if num_steps == 1:
        raw_vals = [t_max]
    else:
        step = (1.0 - t_max) / float(num_steps - 1)
        raw_vals = [
            1.0 if i == num_steps - 1 else (t_max + float(i) * step) for i in range(num_steps)
        ]

    for i, raw_t in enumerate(raw_vals):
        truncated = int(raw_t)
        t_f32 = _f32(float(truncated))
        if i > 0 and t_f32 >= timesteps[i - 1]:
            raise ValueError(
                f"num_steps={num_steps} produces non-strictly-decreasing truncated timesteps at step {i}"
            )
        timesteps.append(t_f32)
        # Match NumPy 2.x / Diffusers 0.42.1 float32 weak-scalar rounding across s, 1/s - 1, and mu/(mu + ...).
        s_f32 = _f32(t_f32 / t_max_f32)
        if not math.isfinite(s_f32) or not (0.0 < s_f32 <= 1.0):
            raise ValueError(f"derived sigma {s_f32} outside (0, 1]")
        inv_m1_f32 = _f32(_f32(1.0 / s_f32) - 1.0)
        denom_f32 = _f32(mu_f32 + inv_m1_f32)
        shifted_f32 = _f32(mu_f32 / denom_f32) if denom_f32 > 0.0 else math.nan
        if not math.isfinite(shifted_f32) or not (0.0 < shifted_f32 <= 1.0):
            raise ValueError(f"derived shifted sigma {shifted_f32} outside (0, 1] in float32")
        if i > 0 and shifted_f32 >= sigmas[i - 1]:
            raise ValueError(
                f"num_steps={num_steps} produces non-strictly-decreasing float32 sigmas at step {i}"
            )
        sigmas.append(shifted_f32)
    sigmas.append(0.0)
    return timesteps, sigmas
