# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint, preprocessor, and tokenizer contract validation for NeoMME."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct
from typing import Any

SUPPORTED_TASKS = (
    "image_to_token_features",
    "text_to_token_features",
    "masked_text_to_token_scores",
)
ENCODER_ONLY_TASKS = (
    "image_to_token_features",
    "text_to_token_features",
)
SUPPORTED_PRECISIONS = ("bf16", "fp16", "fp32")
NEOMME_LAYER_TYPES = ("full_attention", "sliding_attention")
DEFAULT_THETA = {"full_attention": 1_000_000.0, "sliding_attention": 10_000.0}
DEFAULT_PARTIAL_ROTARY = {"full_attention": 0.25, "sliding_attention": 1.0}
DEFAULT_LONG_SLIDING_WINDOW = 1024
MIN_SEQUENCE_LENGTH = 4
MAX_SUPPORTED_SEQUENCE_LENGTH = 4096
DEFAULT_MAX_SEQUENCE_LENGTH = 2048

_INT32_MAX = 2_147_483_647
_MAX_VOCAB_SIZE = 2_097_152
_MAX_LAYERS = 256
_MAX_HIDDEN_SIZE = 65_536
_MAX_INTERMEDIATE_SIZE = 262_144
_MAX_HEADS = 1024
_MAX_HEAD_DIM = 4096
_MAX_POS_EMBEDDINGS = 1_048_576
_ASCII_INDEX_RE = re.compile(r"\A[0-9]+\Z")
_ABSENT = object()


def _byte_level_alphabet() -> dict[int, str]:
    table: dict[int, str] = {}
    extra = 0
    for b in range(256):
        is_direct = (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF)
        if is_direct:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return table


BYTE_LEVEL_ALPHABET = _byte_level_alphabet()
BYTE_LEVEL_CHARS = frozenset(BYTE_LEVEL_ALPHABET.values())


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


_REL_REPO_BLOB_RE = re.compile(r"\A\.\./\.\./blobs/[A-Za-z0-9._-]+\Z")
_REL_XET_BLOB_RE = re.compile(r"\A\.\./\.\./\.\./blobs/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?\Z")
_REL_SHARED_BLOB_HOP_RE = re.compile(r"\A\.\./\.\./blobs/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?\Z")


def _has_no_symlink_between(ancestor: Path, descendant: Path) -> bool:
    cur = descendant
    while cur != ancestor:
        if cur.is_symlink():
            return False
        if cur.parent == cur:
            return False
        cur = cur.parent
    return not ancestor.is_symlink()


def validate_snapshot_file_path(model_dir: Path, rel_name: str, label: str = "file") -> Path:
    """Resolve a file inside model_dir, permitting only in-root files or relative HF Hub blobs."""
    rel_path = Path(rel_name)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise ValueError(f"unsafe {label} path {rel_name!r}")

    model_root = Path(os.path.abspath(model_dir))
    cur = model_root
    for part in rel_path.parts[:-1]:
        cur = cur / part
        if cur.is_symlink() or not cur.is_dir():
            raise ValueError(f"unsafe directory component in {label} {rel_name!r}")

    entry = cur / rel_path.parts[-1]
    if not entry.is_file():
        raise ValueError(f"missing {label}: {entry}")

    resolved = entry.resolve()
    resolved_model_root = model_dir.resolve()
    if not entry.is_symlink() and resolved.is_relative_to(resolved_model_root):
        return resolved
    if entry.is_symlink() and resolved.is_relative_to(resolved_model_root):
        if _has_no_symlink_between(resolved_model_root, resolved):
            return resolved
        raise ValueError(f"{label} {rel_name!r} traverses nested symlink")

    # External symlinks are allowed only for top-level files in a Hugging Face Hub snapshot
    # (`<cache>/models--<org>--<repo>/snapshots/<rev>/<file>`) whose raw link target is a strict
    # relative `../../blobs/<hash>` or `../../../blobs/...` path into a non-symlink `blobs/` dir.
    if len(rel_path.parts) == 1 and entry.is_symlink():
        raw_link = os.readlink(entry)
        snapshots_dir = model_root.parent
        repo_dir = snapshots_dir.parent
        if (
            snapshots_dir.name == "snapshots"
            and repo_dir.name.startswith("models--")
            and not snapshots_dir.is_symlink()
            and not repo_dir.is_symlink()
        ):
            if _REL_REPO_BLOB_RE.fullmatch(raw_link) is not None:
                blob_dir = repo_dir / "blobs"
                if blob_dir.is_dir() and not blob_dir.is_symlink():
                    repo_blob = blob_dir / raw_link.removeprefix("../../blobs/")
                    if not repo_blob.is_symlink():
                        resolved_blob_dir = blob_dir.resolve()
                        if resolved.is_relative_to(resolved_blob_dir) and _has_no_symlink_between(
                            resolved_blob_dir, resolved
                        ):
                            return resolved
                    else:
                        # hf-xet two-hop layout: snapshots/<rev>/<file> -> ../../blobs/<sha>
                        # -> ../../blobs/<prefix>/<xet_hash> inside <cache_root>/blobs.
                        hop_link = os.readlink(repo_blob)
                        cache_root = repo_dir.parent
                        shared_blobs = cache_root / "blobs"
                        if (
                            _REL_SHARED_BLOB_HOP_RE.fullmatch(hop_link) is not None
                            and not cache_root.is_symlink()
                            and shared_blobs.is_dir()
                            and not shared_blobs.is_symlink()
                        ):
                            resolved_shared = shared_blobs.resolve()
                            if resolved.is_relative_to(resolved_shared) and _has_no_symlink_between(
                                resolved_shared, resolved
                            ):
                                return resolved
            elif _REL_XET_BLOB_RE.fullmatch(raw_link) is not None:
                cache_root = repo_dir.parent
                blob_dir = cache_root / "blobs"
                if (
                    not cache_root.is_symlink()
                    and blob_dir.is_dir()
                    and not blob_dir.is_symlink()
                ):
                    resolved_blob_dir = blob_dir.resolve()
                    if resolved.is_relative_to(resolved_blob_dir) and _has_no_symlink_between(
                        resolved_blob_dir, resolved
                    ):
                        return resolved

    raise ValueError(f"{label} {rel_name!r} resolves outside snapshot and Hub blobs")


MAX_JSON_METADATA_BYTES = 16 * 1024 * 1024
MAX_TOKENIZER_JSON_BYTES = 64 * 1024 * 1024
MAX_RUNTIME_JSON_BYTES = 1 * 1024 * 1024
MAX_ENGINE_PLAN_BYTES = 8 * (1 << 30)


def _read_bounded_bytes(target: Path, label: str, max_bytes: int) -> bytes:
    if not target.is_file():
        raise ValueError(f"missing {label}: {target}")
    with target.open("rb") as handle:
        raw_bytes = handle.read(max_bytes + 1)
    if not raw_bytes or len(raw_bytes) > max_bytes:
        raise ValueError(f"{label} size must be in [1, {max_bytes}] bytes")
    return raw_bytes


def read_json_object(
    path: Path,
    label: str,
    *,
    model_dir: Path | None = None,
    max_bytes: int = MAX_JSON_METADATA_BYTES,
) -> dict[str, Any]:
    target = (
        validate_snapshot_file_path(model_dir, path.name, label) if model_dir is not None else path
    )
    raw_bytes = _read_bounded_bytes(target, label, max_bytes)
    if b"\x00" in raw_bytes:
        raise ValueError(f"{label} contains raw NUL bytes: {path}")
    try:
        text = raw_bytes.decode("utf-8")
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON in {label} ({path}): {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be a JSON object: {path}")
    return value


def _req_int(
    obj: dict[str, Any],
    key: str,
    *,
    default: Any = _ABSENT,
    minimum: int = 1,
    maximum: int = _INT32_MAX,
    allow_none: bool = False,
) -> int | None:
    val = obj.get(key, _ABSENT)
    if val is _ABSENT:
        if default is _ABSENT:
            raise ValueError(f"missing required integer field {key!r}")
        val = default
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"field {key!r} must be an integer, got null")
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"field {key!r} must be an integer, got {type(val).__name__}")
    if val < minimum or val > maximum:
        raise ValueError(f"field {key!r} ({val}) must be in [{minimum}, {maximum}]")
    return val


def _req_bool(obj: dict[str, Any], key: str, *, default: Any = _ABSENT) -> bool:
    val = obj.get(key, _ABSENT)
    if val is _ABSENT:
        if default is _ABSENT:
            raise ValueError(f"missing required boolean field {key!r}")
        val = default
    if not isinstance(val, bool):
        raise ValueError(f"field {key!r} must be a boolean, got {type(val).__name__}")
    return val


def _req_float(
    obj: dict[str, Any],
    key: str,
    *,
    default: Any = _ABSENT,
    allow_none: bool = False,
) -> float | None:
    val = obj.get(key, _ABSENT)
    if val is _ABSENT:
        if default is _ABSENT:
            raise ValueError(f"missing required numeric field {key!r}")
        val = default
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"field {key!r} must be a finite number, got null")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"field {key!r} must be a finite number, got {val!r}")
    try:
        val_f = float(val)
    except OverflowError as error:
        raise ValueError(f"field {key!r} overflows float64") from error
    if not math.isfinite(val_f):
        raise ValueError(f"field {key!r} must be a finite number, got {val!r}")
    return val_f


def _to_f32(value: float) -> float:
    try:
        return float(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        return math.copysign(math.inf, value)


def _finite_positive_f32(value: float, label: str) -> float:
    f32 = _to_f32(value)
    if not math.isfinite(f32) or f32 <= 0.0:
        raise ValueError(f"{label} ({value}) must be positive and finite in float32")
    return f32


@dataclass(frozen=True)
class RopeSpec:
    rope_theta: float
    partial_rotary_factor: float
    rotary_dim: int


@dataclass(frozen=True)
class NeoMMEModelConfig:
    architectures: tuple[str, ...]
    has_mlm_head: bool
    tie_word_embeddings: bool
    vocab_size: int
    embedding_rank: int
    hidden_size: int
    intermediate_size: int
    hidden_act: str
    mlp_bias: bool
    attention_bias: bool
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    norm_eps: float
    residual_multiplier: float
    patch_size: int
    patch_dim: int
    layer_types: tuple[str, ...]
    sliding_windows: tuple[int | None, ...]
    value_embedding_layers: tuple[int, ...]
    rope_specs: dict[str, RopeSpec]
    pad_token_id: int
    document_token_id: int
    image_token_id: int


@dataclass(frozen=True)
class NeoMMEPreprocessConfig:
    do_convert_rgb: bool
    do_resize: bool
    do_rescale: bool
    do_normalize: bool
    patch_size: int
    resample: int
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    max_side: int | None
    min_pixels: int | None
    max_pixels: int | None


@dataclass(frozen=True)
class NeoMMETokenizerContract:
    payload: bytes
    vocabulary_id: str
    vocab_entries: int
    pad_token: str
    document_token: str
    image_token: str
    mask_token: str
    row_token: str
    pad_token_id: int
    document_token_id: int
    image_token_id: int
    mask_token_id: int
    row_token_id: int


def load_model_config(model_dir: Path) -> NeoMMEModelConfig:
    raw = read_json_object(model_dir / "config.json", "config.json", model_dir=model_dir)
    model_type = raw.get("model_type", _ABSENT)
    if model_type is not _ABSENT:
        if not isinstance(model_type, str) or model_type != "neomme":
            raise ValueError(f"unsupported model_type {model_type!r}; expected 'neomme'")

    archs_raw = raw.get("architectures", _ABSENT)
    if archs_raw is _ABSENT:
        architectures = ("NeoMMEModel",)
    else:
        if not isinstance(archs_raw, list) or not archs_raw or any(
            not isinstance(a, str) for a in archs_raw
        ):
            raise ValueError("config.json 'architectures' must be a non-empty string list")
        if any(a not in {"NeoMMEModel", "NeoMMEForMaskedLM"} for a in archs_raw):
            raise ValueError(f"unsupported NeoMME architectures: {archs_raw!r}")
        architectures = tuple(archs_raw)

    if model_type is _ABSENT and "architectures" not in raw:
        raise ValueError("config.json must declare model_type='neomme' or NeoMME architectures")

    vocab_size = int(_req_int(raw, "vocab_size", default=131072, minimum=16, maximum=_MAX_VOCAB_SIZE))
    embedding_rank = int(
        _req_int(raw, "embedding_rank", default=256, maximum=_MAX_HIDDEN_SIZE)
    )
    hidden_size = int(_req_int(raw, "hidden_size", default=1024, maximum=_MAX_HIDDEN_SIZE))
    intermediate_size = int(
        _req_int(raw, "intermediate_size", default=3584, maximum=_MAX_INTERMEDIATE_SIZE)
    )
    num_hidden_layers = int(
        _req_int(raw, "num_hidden_layers", default=17, maximum=_MAX_LAYERS)
    )
    num_attention_heads = int(
        _req_int(raw, "num_attention_heads", default=16, maximum=_MAX_HEADS)
    )
    num_key_value_heads = int(
        _req_int(raw, "num_key_value_heads", default=4, maximum=_MAX_HEADS)
    )
    head_dim = int(_req_int(raw, "head_dim", default=64, maximum=_MAX_HEAD_DIM))
    max_position_embeddings = int(
        _req_int(
            raw,
            "max_position_embeddings",
            default=16384,
            minimum=4,
            maximum=_MAX_POS_EMBEDDINGS,
        )
    )
    patch_size = int(_req_int(raw, "patch_size", default=32, maximum=256))
    _req_int(raw, "embedding_dim", default=128, maximum=_MAX_HIDDEN_SIZE)

    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError(
            f"num_key_value_heads ({num_key_value_heads}) must divide "
            f"num_attention_heads ({num_attention_heads})"
        )
    if num_attention_heads * head_dim > _MAX_HIDDEN_SIZE:
        raise ValueError("num_attention_heads * head_dim exceeds supported width")

    hidden_act = raw.get("hidden_act", "relu2")
    if not isinstance(hidden_act, str) or hidden_act != "relu2":
        raise ValueError(f"unsupported hidden_act {hidden_act!r}; NeoMME requires 'relu2'")

    mlp_bias = _req_bool(raw, "mlp_bias", default=False)
    attention_bias = _req_bool(raw, "attention_bias", default=False)
    tie_word_embeddings = _req_bool(raw, "tie_word_embeddings", default=True)

    dropout = float(_req_float(raw, "attention_dropout", default=0.0))
    if dropout < 0.0 or dropout >= 1.0:
        raise ValueError(f"attention_dropout ({dropout}) must be in [0.0, 1.0)")

    norm_eps = _finite_positive_f32(float(_req_float(raw, "norm_eps", default=1e-6)), "norm_eps")
    raw_res_mult = _req_float(raw, "residual_multiplier", default=None, allow_none=True)
    if raw_res_mult is None:
        raw_res_mult = (2.0 * num_hidden_layers) ** -0.5
    residual_multiplier = _finite_positive_f32(raw_res_mult, "residual_multiplier")

    layer_types_raw = raw.get("layer_types", None)
    if layer_types_raw is None:
        layer_types = tuple(
            "full_attention"
            if (i + 1) % 6 == 0 or i == num_hidden_layers - 1
            else "sliding_attention"
            for i in range(num_hidden_layers)
        )
    else:
        if not isinstance(layer_types_raw, list) or any(
            not isinstance(item, str) for item in layer_types_raw
        ):
            raise ValueError("layer_types must be a list of strings")
        if len(layer_types_raw) != num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(layer_types_raw)}) must equal "
                f"num_hidden_layers ({num_hidden_layers})"
            )
        invalid = sorted(set(layer_types_raw).difference(NEOMME_LAYER_TYPES))
        if invalid:
            raise ValueError(f"invalid layer_types entries: {invalid}")
        layer_types = tuple(layer_types_raw)

    if "full_attention" not in layer_types:
        raise ValueError("layer_types must contain at least one 'full_attention' layer")

    base_window = _req_int(raw, "sliding_window", default=256, minimum=1, allow_none=True)
    sliding_windows_list: list[int | None] = [None] * num_hidden_layers
    if "per_layer_config" not in raw:
        sliding_idx = 0
        for idx, ltype in enumerate(layer_types):
            if ltype == "full_attention":
                sliding_windows_list[idx] = None
            else:
                sliding_windows_list[idx] = (
                    DEFAULT_LONG_SLIDING_WINDOW if (sliding_idx % 2 == 1) else base_window
                )
                sliding_idx += 1
    else:
        plc = raw["per_layer_config"]
        if not isinstance(plc, dict):
            raise ValueError("per_layer_config must be a JSON object")
        seen_indices: set[int] = set()
        overrides: dict[int, int | None] = {}
        for key, entry in plc.items():
            if not isinstance(key, str) or _ASCII_INDEX_RE.fullmatch(key) is None:
                raise ValueError(f"per_layer_config key {key!r} must be ASCII digits")
            layer_idx = int(key)
            if key not in {str(layer_idx), f"{layer_idx:02d}"}:
                raise ValueError(f"per_layer_config key {key!r} has unsupported zero padding")
            if layer_idx < 0 or layer_idx >= num_hidden_layers:
                raise ValueError(
                    f"per_layer_config index {layer_idx} out of range 0..{num_hidden_layers - 1}"
                )
            if layer_idx in seen_indices:
                raise ValueError(f"duplicate per_layer_config index {layer_idx} (key {key!r})")
            seen_indices.add(layer_idx)
            if not isinstance(entry, dict):
                raise ValueError(f"per_layer_config[{key!r}] must be a JSON object")
            extra_plc = sorted(set(entry.keys()) - {"sliding_window"})
            if extra_plc:
                raise ValueError(
                    f"unsupported per_layer_config[{key!r}] fields: {extra_plc}"
                )
            if "sliding_window" in entry:
                overrides[layer_idx] = _req_int(
                    entry, "sliding_window", minimum=1, allow_none=True
                )
        for idx in range(num_hidden_layers):
            sliding_windows_list[idx] = overrides.get(idx, base_window)

    for idx, win in enumerate(sliding_windows_list):
        if win is not None and win < 1:
            raise ValueError(f"layer {idx} sliding_window must be null or >= 1, got {win}")

    legacy_theta = _req_float(raw, "rope_theta", default=None, allow_none=True)
    if legacy_theta is not None and legacy_theta <= 0.0:
        raise ValueError("rope_theta must be positive")
    rope_raw = raw.get("rope_parameters", None)
    if rope_raw is not None and not isinstance(rope_raw, dict):
        raise ValueError("rope_parameters must be a JSON object or null")

    rope_specs: dict[str, RopeSpec] = {}
    for ltype in sorted(set(layer_types)):
        sub = {} if rope_raw is None else rope_raw.get(ltype, _ABSENT)
        if sub is _ABSENT:
            sub = {}
        if not isinstance(sub, dict):
            raise ValueError(f"rope_parameters[{ltype!r}] must be a JSON object")
        rope_type = sub.get("rope_type", "default")
        if not isinstance(rope_type, str) or rope_type != "default":
            raise ValueError(
                f"rope_parameters[{ltype!r}]['rope_type']={rope_type!r} is unsupported; "
                "only 'default' is supported"
            )
        default_theta = legacy_theta if legacy_theta is not None else DEFAULT_THETA[ltype]
        theta = float(_req_float(sub, "rope_theta", default=default_theta))
        if theta <= 0.0:
            raise ValueError(f"rope_parameters[{ltype!r}]['rope_theta'] must be positive")
        prf = float(_req_float(sub, "partial_rotary_factor", default=DEFAULT_PARTIAL_ROTARY[ltype]))
        if not (0.0 < prf <= 1.0):
            raise ValueError(
                f"rope_parameters[{ltype!r}]['partial_rotary_factor'] ({prf}) must be in (0, 1]"
            )
        rotary_dim = int(head_dim * prf)
        if rotary_dim < 4 or rotary_dim % 4 != 0:
            raise ValueError(
                f"rope_parameters[{ltype!r}]['partial_rotary_factor']={prf} with "
                f"head_dim={head_dim} must truncate to a positive multiple of 4 (got {rotary_dim})"
            )
        theta_f32 = _to_f32(theta)
        if not math.isfinite(theta_f32) or theta_f32 <= 0.0:
            raise ValueError(f"rope_parameters[{ltype!r}] overflows or underflows in float32")
        for step in range(0, rotary_dim, 2):
            exp_f32 = _to_f32(step / float(rotary_dim))
            try:
                denom = _to_f32(theta_f32**exp_f32)
            except OverflowError as error:
                raise ValueError(f"rope_parameters[{ltype!r}] overflows in float32") from error
            if not math.isfinite(denom) or denom <= 0.0:
                raise ValueError(f"rope_parameters[{ltype!r}] overflows or underflows in float32")
            inv_f = _to_f32(1.0 / denom)
            max_ang = _to_f32(_to_f32(max_position_embeddings - 1) * inv_f)
            if not (math.isfinite(inv_f) and inv_f > 0.0 and math.isfinite(max_ang)):
                raise ValueError(f"rope_parameters[{ltype!r}] overflows or underflows in float32")
        rope_specs[ltype] = RopeSpec(
            rope_theta=theta,
            partial_rotary_factor=prf,
            rotary_dim=rotary_dim,
        )

    pad_token_id = int(_req_int(raw, "pad_token_id", default=0, minimum=0, maximum=vocab_size - 1))
    document_token_id = int(
        _req_int(raw, "document_token_id", default=5, minimum=0, maximum=vocab_size - 1)
    )
    image_token_id = int(
        _req_int(raw, "image_token_id", default=6, minimum=0, maximum=vocab_size - 1)
    )
    if len({pad_token_id, document_token_id, image_token_id}) != 3:
        raise ValueError("pad_token_id, document_token_id, and image_token_id must be distinct")

    global_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    value_embedding_layers = tuple(sorted({global_layers[0], global_layers[-1]}))
    has_mlm_head = ("NeoMMEForMaskedLM" in architectures) or tie_word_embeddings

    return NeoMMEModelConfig(
        architectures=architectures,
        has_mlm_head=has_mlm_head,
        tie_word_embeddings=tie_word_embeddings,
        vocab_size=vocab_size,
        embedding_rank=embedding_rank,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        mlp_bias=mlp_bias,
        attention_bias=attention_bias,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        norm_eps=norm_eps,
        residual_multiplier=residual_multiplier,
        patch_size=patch_size,
        patch_dim=3 * patch_size * patch_size,
        layer_types=layer_types,
        sliding_windows=tuple(sliding_windows_list),
        value_embedding_layers=value_embedding_layers,
        rope_specs=rope_specs,
        pad_token_id=pad_token_id,
        document_token_id=document_token_id,
        image_token_id=image_token_id,
    )


def _req_channel_triple(
    obj: dict[str, Any], key: str, default: tuple[float, float, float], *, positive: bool
) -> tuple[float, float, float]:
    val = obj.get(key, list(default))
    if not isinstance(val, list) or len(val) != 3:
        raise ValueError(f"image_processor.{key} must be a 3-element numeric list")
    out: list[float] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"image_processor.{key} entries must be finite numbers")
        try:
            item_f = float(item)
        except OverflowError as error:
            raise ValueError(f"image_processor.{key} entry overflows float64") from error
        if not math.isfinite(item_f) or abs(item_f) > float.fromhex("0x1.fffffep+127"):
            raise ValueError(f"image_processor.{key} entries must be finite in float32")
        f = _to_f32(item_f)
        if not math.isfinite(f):
            raise ValueError(f"image_processor.{key} entries must be finite in float32")
        if positive and f <= 0.0:
            raise ValueError(f"image_processor.{key} entries must be positive in float32")
        out.append(f)
    return (out[0], out[1], out[2])


def load_preprocess_config(
    model_dir: Path, model_config: NeoMMEModelConfig
) -> NeoMMEPreprocessConfig:
    proc_path = model_dir / "processor_config.json"
    pre_path = model_dir / "preprocessor_config.json"
    if proc_path.is_file():
        outer = read_json_object(proc_path, "processor_config.json", model_dir=model_dir)
        raw = outer.get("image_processor", outer)
        if not isinstance(raw, dict):
            raise ValueError("processor_config.json 'image_processor' must be a JSON object")
    elif pre_path.is_file():
        raw = read_json_object(pre_path, "preprocessor_config.json", model_dir=model_dir)
    else:
        raise ValueError(f"missing processor_config.json in {model_dir}")

    ip_type = raw.get("image_processor_type", "NeoMMEImageProcessor")
    if not isinstance(ip_type, str) or ip_type != "NeoMMEImageProcessor":
        raise ValueError(f"unsupported image_processor_type {ip_type!r}")

    do_convert_rgb = _req_bool(raw, "do_convert_rgb", default=True)
    if not do_convert_rgb:
        raise ValueError("NeoMME requires do_convert_rgb=true")
    do_resize = _req_bool(raw, "do_resize", default=True)
    do_rescale = _req_bool(raw, "do_rescale", default=True)
    do_normalize = _req_bool(raw, "do_normalize", default=True)

    patch_size = int(_req_int(raw, "patch_size", default=32, maximum=256))
    if patch_size != model_config.patch_size:
        raise ValueError(
            f"image_processor.patch_size ({patch_size}) disagrees with "
            f"config.patch_size ({model_config.patch_size})"
        )

    resample = int(_req_int(raw, "resample", default=2, minimum=0, maximum=10))
    if do_resize and resample != 2:
        raise ValueError(f"NeoMME image_processor supports bilinear resample=2 only, got {resample}")

    rescale_factor = float(_req_float(raw, "rescale_factor", default=1.0 / 255.0))
    if do_rescale:
        f32_min_normal = float.fromhex("0x1.0p-126")
        f32_max = float.fromhex("0x1.fffffep+127")
        if rescale_factor < f32_min_normal or rescale_factor > f32_max:
            raise ValueError("image_processor.rescale_factor overflows or underflows in float32")
        if do_normalize:
            if rescale_factor <= (1.0 / f32_max):
                raise ValueError(
                    "image_processor.rescale_factor reciprocal overflows in float32"
                )
            inv_rf_f32 = _to_f32(1.0 / rescale_factor)
            if not (math.isfinite(inv_rf_f32) and inv_rf_f32 > 0.0):
                raise ValueError(
                    "image_processor.rescale_factor reciprocal overflows in float32"
                )

    # Always validate float32 storage of image_mean and image_std, mirroring the C++ load check.
    image_mean = _req_channel_triple(raw, "image_mean", (0.5, 0.5, 0.5), positive=False)
    image_std = _req_channel_triple(raw, "image_std", (0.5, 0.5, 0.5), positive=True)

    for c in range(3):
        if do_rescale and do_normalize:
            inv_rescale = 1.0 / rescale_factor
            eff_mean = _to_f32(image_mean[c] * _to_f32(inv_rescale))
            eff_std = _to_f32(image_std[c] * _to_f32(inv_rescale))
            if not (math.isfinite(eff_mean) and math.isfinite(eff_std) and eff_std > 0.0):
                raise ValueError("fused float32 image_mean/image_std/rescale_factor is non-finite")
            lo = _to_f32(_to_f32(0.0 - eff_mean) / eff_std)
            hi = _to_f32(_to_f32(255.0 - eff_mean) / eff_std)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo != hi):
                raise ValueError("fused float32 pixel normalization collapses or overflows")
        elif do_normalize:
            lo = _to_f32(_to_f32(0.0 - image_mean[c]) / image_std[c])
            hi = _to_f32(_to_f32(255.0 - image_mean[c]) / image_std[c])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo != hi):
                raise ValueError("float32 pixel normalization collapses or overflows")
        elif do_rescale:
            hi = _to_f32(255.0 * _to_f32(rescale_factor))
            if not (math.isfinite(hi) and hi > 0.0):
                raise ValueError("float32 pixel rescaling overflows or underflows")

    max_side = _req_int(raw, "max_side", default=None, minimum=1, allow_none=True)
    size_raw = raw.get("size", None)
    min_pixels: int | None = None
    max_pixels: int | None = None
    if size_raw is not None:
        if not isinstance(size_raw, dict) or set(size_raw.keys()) != {"min_pixels", "max_pixels"}:
            raise ValueError("image_processor.size must be null or {min_pixels, max_pixels}")
        min_pixels = int(_req_int(size_raw, "min_pixels", minimum=1, maximum=_INT32_MAX))
        max_pixels = int(_req_int(size_raw, "max_pixels", minimum=1, maximum=_INT32_MAX))
        if min_pixels > max_pixels:
            raise ValueError("image_processor.size min_pixels must not exceed max_pixels")

    return NeoMMEPreprocessConfig(
        do_convert_rgb=do_convert_rgb,
        do_resize=do_resize,
        do_rescale=do_rescale,
        do_normalize=do_normalize,
        patch_size=patch_size,
        resample=resample,
        rescale_factor=rescale_factor,
        image_mean=image_mean,
        image_std=image_std,
        max_side=max_side,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )


def _extract_token_string(tok_cfg: dict[str, Any], key: str, default: str) -> str:
    val = tok_cfg.get(key, default)
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str) and val["content"]:
        return val["content"]
    raise ValueError(f"tokenizer_config.json {key!r} must be a non-empty token string")


def validate_tokenizer_contract(
    model_dir: Path, model_config: NeoMMEModelConfig
) -> NeoMMETokenizerContract:
    tok_path = validate_snapshot_file_path(model_dir, "tokenizer.json", "tokenizer.json")
    payload = _read_bounded_bytes(tok_path, "tokenizer.json", MAX_TOKENIZER_JSON_BYTES)
    if b"\x00" in payload:
        raise ValueError(f"tokenizer.json contains raw NUL bytes: {tok_path}")
    try:
        tok_text = payload.decode("utf-8")
        tok_obj = json.loads(tok_text, object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON in tokenizer.json ({tok_path}): {error}") from error
    if not isinstance(tok_obj, dict):
        raise ValueError(f"tokenizer.json root must be a JSON object: {tok_path}")

    if tok_obj.get("version") != "1.0":
        raise ValueError(f"tokenizer.json version must be '1.0', got {tok_obj.get('version')!r}")
    if tok_obj.get("normalizer") is not None:
        raise ValueError("NeoMME tokenizer.json must have normalizer=null")
    if tok_obj.get("truncation") is not None:
        raise ValueError("NeoMME tokenizer.json must have truncation=null")
    if tok_obj.get("padding") is not None:
        raise ValueError("NeoMME tokenizer.json must have padding=null")

    pre = tok_obj.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise ValueError("NeoMME tokenizer requires Sequence([Digits, ByteLevel]) pre_tokenizer")
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError("NeoMME pre_tokenizer must have exactly [Digits, ByteLevel]")
    digits_step, bl_step = steps
    if (
        not isinstance(digits_step, dict)
        or digits_step.get("type") != "Digits"
        or digits_step.get("individual_digits") is not True
    ):
        raise ValueError("NeoMME pre_tokenizer[0] must be Digits(individual_digits=true)")
    if (
        not isinstance(bl_step, dict)
        or bl_step.get("type") != "ByteLevel"
        or bl_step.get("add_prefix_space") is not False
        or bl_step.get("use_regex") is not False
        or not isinstance(bl_step.get("trim_offsets"), bool)
    ):
        raise ValueError(
            "NeoMME pre_tokenizer[1] must be ByteLevel(add_prefix_space=false, use_regex=false)"
        )

    dec = tok_obj.get("decoder")
    if (
        not isinstance(dec, dict)
        or dec.get("type") != "ByteLevel"
        or not isinstance(dec.get("add_prefix_space"), bool)
        or not isinstance(dec.get("trim_offsets"), bool)
        or not isinstance(dec.get("use_regex"), bool)
    ):
        raise ValueError(
            "NeoMME tokenizer requires a ByteLevel decoder with boolean add_prefix_space, "
            "trim_offsets, and use_regex"
        )

    post = tok_obj.get("post_processor")
    if post is not None:
        if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
            raise ValueError("unsupported tokenizer post_processor")
        single = post.get("single")
        pair = post.get("pair")
        special_map = post.get("special_tokens")
        if (
            not isinstance(single, list)
            or single != [{"Sequence": {"id": "A", "type_id": 0}}]
            or not isinstance(pair, list)
            or not isinstance(special_map, dict)
            or special_map != {}
        ):
            raise ValueError(
                "NeoMME tokenizer post_processor must keep single Sequence(A) with no special_tokens"
            )

    try:
        from tokenizers import Tokenizer
    except ImportError:
        Tokenizer = None
    if Tokenizer is not None:
        try:
            Tokenizer.from_str(payload.decode("utf-8"))
        except Exception as error:
            raise ValueError(f"tokenizer.json rejected by tokenizers.Tokenizer: {error}") from error

    model = tok_obj.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("NeoMME tokenizer model must be BPE")
    if model.get("dropout") is not None:
        raise ValueError("NeoMME tokenizer BPE dropout must be null")
    if model.get("continuing_subword_prefix") not in (None, ""):
        raise ValueError("NeoMME tokenizer continuing_subword_prefix is unsupported")
    if model.get("end_of_word_suffix") not in (None, ""):
        raise ValueError("NeoMME tokenizer end_of_word_suffix is unsupported")
    if model.get("fuse_unk", False) is not False:
        raise ValueError("NeoMME tokenizer fuse_unk must be false")
    if "byte_fallback" in model and not isinstance(model["byte_fallback"], bool):
        raise ValueError("NeoMME tokenizer byte_fallback must be a boolean")
    if model.get("ignore_merges", False) is not False:
        raise ValueError("NeoMME tokenizer ignore_merges must be false")
    unk_token = model.get("unk_token", None)
    if unk_token is not None and (not isinstance(unk_token, str) or not unk_token):
        raise ValueError("NeoMME tokenizer unk_token must be null or a non-empty string")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("tokenizer.json model.vocab must be a non-empty object")
    token_to_id: dict[str, int] = {}
    id_to_token: dict[int, str] = {}
    for token_str, token_id in vocab.items():
        if not isinstance(token_str, str) or token_str == "":
            raise ValueError("tokenizer vocab keys must be non-empty strings")
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"invalid vocab id for {token_str!r}: {token_id!r}")
        if token_id in id_to_token:
            raise ValueError(f"duplicate base vocab id {token_id}")
        token_to_id[token_str] = token_id
        id_to_token[token_id] = token_str

    base_count = len(token_to_id)
    if set(id_to_token.keys()) != set(range(base_count)):
        raise ValueError("base tokenizer vocabulary IDs must be contiguous 0..N-1")

    # Require ByteLevel base tokens for all printable ASCII, tab/LF, and valid UTF-8 multibyte
    # bytes (0x80..0xBF, 0xC2..0xF4). NeoMME-260M omits unused/control bytes such as 0x00, 0x0D,
    # 0xC0..0xC1, and 0xF5..0xFF when trained on normalized UTF-8 text.
    required_utf8_bytes = (
        [0x09, 0x0A]
        + list(range(0x20, 0x7F))
        + list(range(0x80, 0xC0))
        + list(range(0xC2, 0xF5))
    )
    byte_fallback = bool(model.get("byte_fallback", False))
    for byte_val in required_utf8_bytes:
        symbol = BYTE_LEVEL_ALPHABET[byte_val]
        if symbol in token_to_id:
            continue
        if byte_fallback and all(
            f"<0x{ub:02X}>" in token_to_id for ub in symbol.encode("utf-8")
        ):
            continue
        raise ValueError(f"missing ByteLevel base token for byte {byte_val} ({symbol!r})")
    if unk_token is not None and unk_token not in token_to_id:
        raise ValueError(f"unk_token {unk_token!r} missing from model.vocab")

    added_raw = tok_obj.get("added_tokens", [])
    if not isinstance(added_raw, list):
        raise ValueError("tokenizer.json added_tokens must be a list")
    added_contents: set[str] = set()
    next_added_id = base_count
    for entry in added_raw:
        if not isinstance(entry, dict):
            raise ValueError("added_tokens entries must be objects")
        content = entry.get("content")
        aid = entry.get("id")
        if not isinstance(content, str) or content == "":
            raise ValueError("added_tokens content must be non-empty")
        if isinstance(aid, bool) or not isinstance(aid, int) or aid < 0:
            raise ValueError(f"invalid added_token id for {content!r}")
        for flag in ("single_word", "lstrip", "rstrip", "normalized", "special"):
            if not isinstance(entry.get(flag), bool):
                raise ValueError(f"added_token {content!r} missing boolean {flag!r}")
        if entry["single_word"] or entry["lstrip"] or entry["rstrip"] or entry["normalized"]:
            raise ValueError(f"added_token {content!r} uses unsupported stripping/normalization flags")
        if content in added_contents:
            raise ValueError(f"duplicate added_token content {content!r}")
        added_contents.add(content)
        if content in token_to_id:
            if token_to_id[content] != aid:
                raise ValueError(
                    f"added_token {content!r} id {aid} disagrees with model.vocab {token_to_id[content]}"
                )
        else:
            if aid != next_added_id:
                raise ValueError(
                    f"out-of-vocab added_token {content!r} id {aid} must equal {next_added_id}"
                )
            token_to_id[content] = aid
            id_to_token[aid] = content
            next_added_id += 1

    # Mirror native check: every non-added base vocab piece must be ByteLevel chars or <0xNN> byte_fallback.
    byte_fallback_enabled = bool(model.get("byte_fallback", False))
    hex_tokens = {f"<0x{b:02X}>" for b in range(256)}
    for piece in vocab:
        if piece in added_contents:
            continue
        if byte_fallback_enabled and piece in hex_tokens:
            continue
        if any(ch not in BYTE_LEVEL_CHARS for ch in piece):
            raise ValueError(f"non-added base vocab piece {piece!r} contains non-ByteLevel character")

    total_vocab = len(token_to_id)
    if total_vocab > model_config.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary ({total_vocab}) exceeds config.vocab_size ({model_config.vocab_size})"
        )

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("tokenizer.json model.merges must be a list")
    merge_format: str | None = None
    seen_merge_pairs: set[tuple[int, int]] = set()
    for idx, rule in enumerate(merges):
        if isinstance(rule, str):
            if idx == 0 and rule.startswith("#version"):
                continue
            if merge_format == "pair":
                raise ValueError("mixed string and pair merge formats in tokenizer.json")
            merge_format = "string"
            parts = rule.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"invalid merge rule at index {idx}: {rule!r}")
            left, right = parts[0], parts[1]
        elif isinstance(rule, list):
            if merge_format == "string":
                raise ValueError("mixed string and pair merge formats in tokenizer.json")
            merge_format = "pair"
            if (
                len(rule) != 2
                or not isinstance(rule[0], str)
                or not isinstance(rule[1], str)
                or not rule[0]
                or not rule[1]
            ):
                raise ValueError(f"invalid pair merge rule at index {idx}: {rule!r}")
            left, right = rule[0], rule[1]
        else:
            raise ValueError(f"unsupported merge rule type at index {idx}")
        merged = left + right
        if left not in vocab or right not in vocab or merged not in vocab:
            raise ValueError(f"merge rule ({left!r}, {right!r}) -> {merged!r} missing from base vocab")
        if left in added_contents or right in added_contents or merged in added_contents:
            raise ValueError(f"merge rule ({left!r}, {right!r}) references an added token")
        pair_ids = (vocab[left], vocab[right])
        if pair_ids in seen_merge_pairs:
            raise ValueError(f"duplicate merge pair ({left!r}, {right!r}) in tokenizer.json")
        seen_merge_pairs.add(pair_ids)

    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = (
        read_json_object(tok_cfg_path, "tokenizer_config.json", model_dir=model_dir)
        if tok_cfg_path.is_file()
        else {}
    )
    pad_str = _extract_token_string(tok_cfg, "pad_token", "<pad>")
    doc_str = _extract_token_string(tok_cfg, "document_token", "<doc>")
    img_str = _extract_token_string(tok_cfg, "image_token", "<img>")
    mask_str = _extract_token_string(tok_cfg, "mask_token", "<mask>")
    row_str = _extract_token_string(tok_cfg, "row_token", "<row>")

    for name, s in (
        ("pad_token", pad_str),
        ("document_token", doc_str),
        ("image_token", img_str),
        ("mask_token", mask_str),
        ("row_token", row_str),
    ):
        if s not in added_contents:
            raise ValueError(f"{name} ({s!r}) must be declared in tokenizer.json added_tokens")

    pad_id = token_to_id[pad_str]
    doc_id = token_to_id[doc_str]
    img_id = token_to_id[img_str]
    mask_id = token_to_id[mask_str]
    row_id = token_to_id[row_str]

    if pad_id != model_config.pad_token_id:
        raise ValueError(
            f"tokenizer pad_token_id ({pad_id}) != config.pad_token_id ({model_config.pad_token_id})"
        )
    if doc_id != model_config.document_token_id:
        raise ValueError(
            f"tokenizer document_token_id ({doc_id}) != config.document_token_id "
            f"({model_config.document_token_id})"
        )
    if img_id != model_config.image_token_id:
        raise ValueError(
            f"tokenizer image_token_id ({img_id}) != config.image_token_id "
            f"({model_config.image_token_id})"
        )
    if len({pad_id, doc_id, img_id, mask_id, row_id}) != 5:
        raise ValueError("NeoMME special token IDs (pad, doc, img, mask, row) must be distinct")

    return NeoMMETokenizerContract(
        payload=payload,
        vocabulary_id="neomme",
        vocab_entries=total_vocab,
        pad_token=pad_str,
        document_token=doc_str,
        image_token=img_str,
        mask_token=mask_str,
        row_token=row_str,
        pad_token_id=pad_id,
        document_token_id=doc_id,
        image_token_id=img_id,
        mask_token_id=mask_id,
        row_token_id=row_id,
    )
