# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict configuration, tokenizer, and preprocessor validation for Llama 4."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_MAX_SEQUENCE_LENGTH = 2048
MAX_SUPPORTED_SEQUENCE_LENGTH = 32768
DEFAULT_STAGE_LAYERS = 2
PREFILL_CHUNK = 32


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token!r}")


def _is_hex_digest(name: str) -> bool:
    return len(name) in (40, 64) and all(c in "0123456789abcdef" for c in name)


def _configured_hf_cache_roots() -> tuple[Path, ...]:
    """Return canonical Hugging Face Hub cache roots configured for this process."""
    import os

    roots: list[Path] = []
    if hub_cache := os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(hub_cache))
    if hf_home := os.environ.get("HF_HOME"):
        roots.append(Path(hf_home) / "hub")
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        if HF_HUB_CACHE:
            roots.append(Path(HF_HUB_CACHE))
    except ImportError:
        pass
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        if r.is_dir():
            resolved = r.resolve()
            if resolved not in seen:
                seen.add(resolved)
                out.append(resolved)
    return tuple(out)


def _open_dir_nofollow(canonical_dir: Path) -> int:
    """Open an absolute canonical directory by walking every component with O_NOFOLLOW."""
    import os

    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open(canonical_dir.anchor or "/", os.O_RDONLY | o_dir)
    try:
        for part in canonical_dir.parts[1:]:
            nxt = os.open(part, os.O_RDONLY | o_dir | o_nofollow, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _open_rel_nofollow(base_fd: int, parts: tuple[str, ...]) -> int:
    """Walk ``parts`` relative to ``base_fd`` with O_NOFOLLOW (and O_NONBLOCK on leaf)."""
    import os
    import stat

    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    cur_fd = base_fd
    owned = False
    try:
        for name in parts[:-1]:
            nxt = os.open(name, os.O_RDONLY | o_dir | o_nofollow, dir_fd=cur_fd)
            if owned:
                os.close(cur_fd)
            cur_fd = nxt
            owned = True
        leaf_fd = os.open(parts[-1], os.O_RDONLY | o_nofollow | o_nonblock, dir_fd=cur_fd)
    finally:
        if owned:
            os.close(cur_fd)
    if not stat.S_ISREG(os.fstat(leaf_fd).st_mode):
        os.close(leaf_fd)
        raise ValueError(f"Llama 4 checkpoint entry {parts[-1]!r} is not a regular file")
    return leaf_fd


def open_checkpoint_fd(root: Path, filename: str, *, required: bool = True) -> int | None:
    """Open a checkpoint file with O_NOFOLLOW at every component from a canonical root fd."""
    import errno
    import os

    if (
        not isinstance(filename, str)
        or not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(f"Unsafe Llama 4 checkpoint filename: {filename!r}")

    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    root_resolved = root.resolve()
    root_fd = _open_dir_nofollow(root_resolved)
    try:
        try:
            return _open_rel_nofollow(root_fd, (filename,))
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                if required:
                    raise ValueError(f"Missing Llama 4 checkpoint file: {filename!r}") from exc
                return None
            if exc.errno != errno.ELOOP:
                raise

        # Only snapshots anchored inside a configured HF cache root may traverse blob symlinks.
        cache_roots = _configured_hf_cache_roots()
        if (
            root_resolved.parent.name != "snapshots"
            or len(root_resolved.parents) < 3
            or not root_resolved.parents[1].name.startswith("models--")
        ):
            raise ValueError(f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}")
        cache_root = root_resolved.parents[2]
        if cache_root not in cache_roots:
            raise ValueError(f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}")
        link1 = os.readlink(filename, dir_fd=root_fd)
        if not link1.startswith("../../blobs/"):
            raise ValueError(f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}")
        digest = link1[len("../../blobs/") :]
        if not _is_hex_digest(digest):
            raise ValueError(f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}")

        repo_name = root_resolved.parents[1].name
        cache_fd = _open_dir_nofollow(cache_root)
        try:
            try:
                return _open_rel_nofollow(cache_fd, (repo_name, "blobs", digest))
            except OSError as exc:
                if exc.errno != errno.ELOOP:
                    raise ValueError(
                        f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}"
                    ) from exc

            # Two-hop shared HF hub cache: models--*/blobs/<digest> -> ../../blobs/<2hex>/<digest2>.
            repo_fd = os.open(repo_name, os.O_RDONLY | o_dir | o_nofollow, dir_fd=cache_fd)
            try:
                blobs_fd = os.open("blobs", os.O_RDONLY | o_dir | o_nofollow, dir_fd=repo_fd)
                try:
                    link2 = os.readlink(digest, dir_fd=blobs_fd)
                finally:
                    os.close(blobs_fd)
            finally:
                os.close(repo_fd)
            if not link2.startswith("../../blobs/"):
                raise ValueError(
                    f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}"
                )
            parts = link2[len("../../blobs/") :].split("/")
            if (
                len(parts) != 2
                or len(parts[0]) != 2
                or not _is_hex_digest(parts[1])
                or not parts[1].startswith(parts[0])
            ):
                raise ValueError(
                    f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}"
                )
            try:
                return _open_rel_nofollow(cache_fd, ("blobs", parts[0], parts[1]))
            except OSError as exc:
                raise ValueError(
                    f"Llama 4 checkpoint file escapes checkpoint directory: {filename!r}"
                ) from exc
        finally:
            os.close(cache_fd)
    finally:
        os.close(root_fd)


def read_checkpoint_bytes(
    root: Path, filename: str, *, max_bytes: int, required: bool = True
) -> bytes | None:
    """Read a checkpoint file directly from a verified O_NOFOLLOW file descriptor."""
    import os

    fd = open_checkpoint_fd(root, filename, required=required)
    if fd is None:
        return None
    try:
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            chunk = os.read(fd, min(65536, limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if len(data) > max_bytes:
        raise ValueError(f"Llama 4 checkpoint file {filename!r} exceeds {max_bytes}-byte limit")
    return data


def read_json_bytes(raw_bytes: bytes, label: str) -> dict[str, Any]:
    data = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_constant,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {label}")
    return data


def read_checkpoint_json(
    root: Path, filename: str, *, max_bytes: int = 16 << 20, required: bool = True
) -> dict[str, Any] | None:
    raw_bytes = read_checkpoint_bytes(root, filename, max_bytes=max_bytes, required=required)
    if raw_bytes is None:
        return None
    return read_json_bytes(raw_bytes, filename)


def read_json(path: Path, *, max_bytes: int = 16 << 20) -> dict[str, Any]:
    """Read a bounded JSON object while rejecting duplicate keys and NaN/Inf literals."""
    with path.open("rb") as f:
        raw_bytes = f.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Llama 4 JSON file {path.name} exceeds {max_bytes}-byte limit")
    return read_json_bytes(raw_bytes, path.name)


def _require_bool(obj: dict[str, Any], key: str, default: bool | None = None) -> bool:
    if key not in obj:
        if default is None:
            raise ValueError(f"Missing boolean field {key!r}")
        return default
    value = obj[key]
    if type(value) is not bool:
        raise ValueError(f"Field {key!r} must be a boolean")
    return value


def _require_int(
    obj: dict[str, Any],
    key: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    default: int | None = None,
) -> int:
    if key not in obj:
        if default is None:
            raise ValueError(f"Missing integer field {key!r}")
        value = default
    else:
        value = obj[key]
        if type(value) is not int:
            raise ValueError(f"Field {key!r} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"Field {key!r} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"Field {key!r} must be <= {max_value}")
    return value


def _require_float(
    obj: dict[str, Any],
    key: str,
    *,
    min_value: float | None = None,
    exclusive_min: float | None = None,
    default: float | None = None,
) -> float:
    if key not in obj:
        if default is None:
            raise ValueError(f"Missing float field {key!r}")
        value = float(default)
    else:
        raw = obj[key]
        if type(raw) not in (int, float):
            raise ValueError(f"Field {key!r} must be a finite number")
        value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Field {key!r} must be finite")
    if min_value is not None and value < min_value:
        raise ValueError(f"Field {key!r} must be >= {min_value}")
    if exclusive_min is not None and value <= exclusive_min:
        raise ValueError(f"Field {key!r} must be > {exclusive_min}")
    return value


def _require_str(obj: dict[str, Any], key: str, default: str | None = None) -> str:
    if key not in obj:
        if default is None:
            raise ValueError(f"Missing string field {key!r}")
        return default
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"Field {key!r} must be a string")
    return value


def _require_eos_ids(
    obj: dict[str, Any], key: str, vocab_size: int, default: tuple[int, ...]
) -> tuple[int, ...]:
    if key not in obj:
        return default
    raw = obj[key]
    items = raw if isinstance(raw, list) else [raw]
    if not items or any(type(v) is not int or not 0 <= v < vocab_size for v in items):
        raise ValueError(f"Field {key!r} must contain valid integer token IDs")
    if len(set(items)) != len(items):
        raise ValueError(f"Field {key!r} contains duplicate token IDs")
    return tuple(items)


@dataclass(frozen=True)
class RopeScalingConfig:
    rope_type: str
    factor: float = 1.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 1.0
    original_max_position_embeddings: int = 8192

    @classmethod
    def from_raw(cls, raw: Any) -> RopeScalingConfig:
        if raw is None:
            return cls(rope_type="default")
        if not isinstance(raw, dict):
            raise ValueError("rope_scaling must be an object or null")
        rope_type = _require_str(raw, "rope_type", "default")
        if rope_type == "default":
            return cls(rope_type="default")
        if rope_type != "llama3":
            raise ValueError(f"Unsupported Llama 4 rope_type: {rope_type!r}")
        factor = _require_float(raw, "factor", exclusive_min=0.0)
        low = _require_float(raw, "low_freq_factor", exclusive_min=0.0)
        high = _require_float(raw, "high_freq_factor", exclusive_min=0.0)
        if high < low:
            raise ValueError("Llama 4 rope_scaling high_freq_factor must be >= low_freq_factor")
        orig = _require_int(raw, "original_max_position_embeddings", min_value=1)
        return cls(
            rope_type="llama3",
            factor=factor,
            low_freq_factor=low,
            high_freq_factor=high,
            original_max_position_embeddings=orig,
        )


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_channels: int
    image_size: int
    patch_size: int
    norm_eps: float
    pixel_shuffle_ratio: float
    projector_input_dim: int
    projector_output_dim: int
    vision_output_dim: int
    rope_theta: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def shuffle_factor(self) -> int:
        return int(round(1.0 / self.pixel_shuffle_ratio))

    @property
    def output_tokens_per_tile(self) -> int:
        out_grid = self.grid_size // self.shuffle_factor
        return out_grid * out_grid

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VisionConfig:
        model_type = _require_str(raw, "model_type", "llama4_vision_model")
        if model_type != "llama4_vision_model":
            raise ValueError(f"Unsupported Llama 4 vision model_type: {model_type!r}")
        hidden_size = _require_int(raw, "hidden_size", min_value=4, default=768)
        num_heads = _require_int(raw, "num_attention_heads", min_value=1, default=16)
        if hidden_size % num_heads != 0 or (hidden_size // num_heads) % 4 != 0:
            raise ValueError("Vision hidden_size / num_attention_heads must be divisible by 4")
        num_channels = _require_int(raw, "num_channels", min_value=3, max_value=3, default=3)
        image_size = _require_int(raw, "image_size", min_value=14, max_value=2048, default=448)
        patch_size = _require_int(raw, "patch_size", min_value=1, default=14)
        if image_size % patch_size != 0:
            raise ValueError("Vision image_size must be divisible by patch_size")
        pixel_shuffle_ratio = _require_float(
            raw, "pixel_shuffle_ratio", exclusive_min=0.0, default=0.5
        )
        inv = 1.0 / pixel_shuffle_ratio
        if not math.isfinite(inv):
            raise ValueError(
                "Vision pixel_shuffle_ratio does not match exact reference shuffle geometry"
            )
        shuffle_factor = int(round(inv))
        grid = image_size // patch_size
        if (
            shuffle_factor < 1
            or grid % shuffle_factor != 0
            or int(grid * pixel_shuffle_ratio) != grid // shuffle_factor
            or int(hidden_size / pixel_shuffle_ratio) != hidden_size * shuffle_factor
            or int(hidden_size / (pixel_shuffle_ratio**2))
            != hidden_size * shuffle_factor * shuffle_factor
        ):
            raise ValueError(
                "Vision pixel_shuffle_ratio does not match exact reference shuffle geometry"
            )
        out_grid = grid // shuffle_factor
        if out_grid * out_grid > 16384:
            raise ValueError("Vision output_tokens_per_tile exceeds runtime limit 16384")
        intermediate_size = _require_int(raw, "intermediate_size", min_value=1, default=5632)
        if hidden_size * shuffle_factor * shuffle_factor != intermediate_size:
            raise ValueError(
                "Vision intermediate_size must match hidden_size / pixel_shuffle_ratio^2"
            )
        projector_input_dim = _require_int(raw, "projector_input_dim", min_value=1, default=4096)
        projector_output_dim = _require_int(raw, "projector_output_dim", min_value=1, default=4096)
        vision_output_dim = _require_int(raw, "vision_output_dim", min_value=1, default=7680)
        if projector_input_dim != projector_output_dim or vision_output_dim != projector_output_dim:
            raise ValueError(
                "Vision projector_input_dim, projector_output_dim, and vision_output_dim must match"
            )
        if _require_str(raw, "hidden_act", "gelu") != "gelu":
            raise ValueError("Llama 4 vision requires hidden_act='gelu'")
        if _require_bool(raw, "multi_modal_projector_bias", False):
            raise ValueError("Llama 4 vision does not support multi_modal_projector_bias=true")
        if _require_str(raw, "vision_feature_select_strategy", "default") != "default":
            raise ValueError("Llama 4 vision requires vision_feature_select_strategy='default'")
        if _require_int(raw, "vision_feature_layer", default=-1) != -1:
            raise ValueError("Llama 4 vision requires vision_feature_layer=-1")
        if "rope_parameters" in raw and raw["rope_parameters"] is not None:
            rp = raw["rope_parameters"]
            if not isinstance(rp, dict):
                raise ValueError("Vision rope_parameters must be an object")
            if _require_str(rp, "rope_type", "default") != "default":
                raise ValueError("Llama 4 vision supports only default RoPE")
            rope_theta = _require_float(rp, "rope_theta", exclusive_min=0.0, default=10000.0)
        else:
            rope_theta = _require_float(raw, "rope_theta", exclusive_min=0.0, default=10000.0)
        norm_eps = _require_float(raw, "norm_eps", exclusive_min=0.0, default=1e-5)
        if abs(norm_eps - 1e-5) > 1e-12:
            raise ValueError("Llama 4 vision requires norm_eps=1e-5 matching reference LayerNorm")
        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=_require_int(
                raw, "num_hidden_layers", min_value=1, max_value=128, default=34
            ),
            num_attention_heads=num_heads,
            num_channels=num_channels,
            image_size=image_size,
            patch_size=patch_size,
            norm_eps=norm_eps,
            pixel_shuffle_ratio=pixel_shuffle_ratio,
            projector_input_dim=projector_input_dim,
            projector_output_dim=projector_output_dim,
            vision_output_dim=vision_output_dim,
            rope_theta=rope_theta,
        )


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    intermediate_size_mlp: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    num_experts_per_tok: int
    num_local_experts: int
    moe_layers: tuple[int, ...]
    use_qk_norm: bool
    no_rope_layers: tuple[int, ...]
    layer_types: tuple[str, ...]
    attention_chunk_size: int
    attn_temperature_tuning: bool
    floor_scale: int
    attn_scale: float
    rope_theta: float
    rope_scaling: RopeScalingConfig
    bos_token_id: int
    eos_token_ids: tuple[int, ...]

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def query_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TextConfig:
        if _require_str(raw, "model_type", "llama4_text") != "llama4_text":
            raise ValueError("Unsupported Llama 4 text model_type")
        if _require_str(raw, "hidden_act", "silu") != "silu":
            raise ValueError("Llama 4 text requires hidden_act='silu'")
        if _require_bool(raw, "attention_bias", False):
            raise ValueError("Llama 4 text does not support attention_bias=true")
        if _require_bool(raw, "tie_word_embeddings", False):
            raise ValueError("Llama 4 text does not support tie_word_embeddings=true")
        vocab_size = _require_int(raw, "vocab_size", min_value=1, max_value=524288, default=202048)
        hidden_size = _require_int(raw, "hidden_size", min_value=2, max_value=16384, default=5120)
        num_layers = _require_int(raw, "num_hidden_layers", min_value=1, max_value=128, default=48)
        num_heads = _require_int(raw, "num_attention_heads", min_value=1, default=40)
        num_kv_heads = _require_int(
            raw, "num_key_value_heads", min_value=1, max_value=256, default=8
        )
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if "head_dim" in raw and raw["head_dim"] is None:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    "Llama 4 text hidden_size must be divisible by num_attention_heads when head_dim is null"
                )
            head_dim = hidden_size // num_heads
            if not 2 <= head_dim <= 512:
                raise ValueError("Llama 4 inferred text head_dim must be in [2, 512]")
        else:
            head_dim = _require_int(raw, "head_dim", min_value=2, max_value=512, default=128)
        if head_dim % 2 != 0:
            raise ValueError("Llama 4 text head_dim must be even")
        num_experts_per_tok = _require_int(raw, "num_experts_per_tok", min_value=1, default=1)
        if num_experts_per_tok != 1:
            raise ValueError("Llama 4 supports only num_experts_per_tok=1")
        num_local_experts = _require_int(raw, "num_local_experts", min_value=1, default=16)
        interleave = _require_int(raw, "interleave_moe_layer_step", min_value=1, default=1)
        if "moe_layers" in raw and raw["moe_layers"] is not None:
            raw_moe = raw["moe_layers"]
            if (
                not isinstance(raw_moe, list)
                or any(type(i) is not int or not 0 <= i < num_layers for i in raw_moe)
                or len(set(raw_moe)) != len(raw_moe)
            ):
                raise ValueError("Invalid moe_layers in Llama 4 text_config")
            moe_layers = tuple(raw_moe)
        else:
            moe_layers = tuple(range(interleave - 1, num_layers, interleave))

        interval = _require_int(raw, "no_rope_layer_interval", min_value=1, default=4)
        raw_no_rope = raw.get("no_rope_layers")
        if raw_no_rope is None or raw_no_rope == []:
            no_rope_layers = tuple(int((i + 1) % interval != 0) for i in range(num_layers))
        else:
            if (
                not isinstance(raw_no_rope, list)
                or len(raw_no_rope) != num_layers
                or any(type(v) is not int or v not in (0, 1) for v in raw_no_rope)
            ):
                raise ValueError("Invalid no_rope_layers in Llama 4 text_config")
            no_rope_layers = tuple(raw_no_rope)

        if "layer_types" in raw and raw["layer_types"] is not None:
            raw_types = raw["layer_types"]
            if (
                not isinstance(raw_types, list)
                or len(raw_types) != num_layers
                or any(t not in ("chunked_attention", "full_attention") for t in raw_types)
            ):
                raise ValueError("Invalid layer_types in Llama 4 text_config")
            layer_types = tuple(raw_types)
        else:
            layer_types = tuple(
                "chunked_attention" if use_rope else "full_attention" for use_rope in no_rope_layers
            )

        if "rope_parameters" in raw and raw["rope_parameters"] is not None:
            rp = raw["rope_parameters"]
            if not isinstance(rp, dict):
                raise ValueError("text_config.rope_parameters must be an object")
            rope_theta = _require_float(rp, "rope_theta", exclusive_min=0.0, default=500000.0)
            rope_scaling = RopeScalingConfig.from_raw(rp)
        else:
            rope_theta = _require_float(raw, "rope_theta", exclusive_min=0.0, default=500000.0)
            rope_scaling = RopeScalingConfig.from_raw(raw.get("rope_scaling"))

        rms_norm_eps = _require_float(raw, "rms_norm_eps", exclusive_min=0.0, default=1e-5)
        eps32 = _to_fp32(rms_norm_eps)
        if not math.isfinite(eps32) or eps32 <= 0.0 or _to_fp32(math.sqrt(eps32)) <= 0.0:
            raise ValueError("Llama 4 text rms_norm_eps must stay positive after FP32 sqrt")
        bos = _require_int(raw, "bos_token_id", min_value=0, max_value=vocab_size - 1, default=1)
        eos = _require_eos_ids(raw, "eos_token_id", vocab_size, default=(2,))
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=_require_int(raw, "intermediate_size", min_value=1, default=8192),
            intermediate_size_mlp=_require_int(
                raw, "intermediate_size_mlp", min_value=1, default=16384
            ),
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=_require_int(
                raw, "max_position_embeddings", min_value=1, default=4096 * 32
            ),
            rms_norm_eps=rms_norm_eps,
            num_experts_per_tok=num_experts_per_tok,
            num_local_experts=num_local_experts,
            moe_layers=moe_layers,
            use_qk_norm=_require_bool(raw, "use_qk_norm", True),
            no_rope_layers=no_rope_layers,
            layer_types=layer_types,
            attention_chunk_size=_require_int(
                raw, "attention_chunk_size", min_value=1, max_value=(1 << 31) - 1, default=8192
            ),
            attn_temperature_tuning=_require_bool(raw, "attn_temperature_tuning", True),
            floor_scale=_require_int(raw, "floor_scale", min_value=1, default=8192),
            attn_scale=_require_float(raw, "attn_scale", min_value=0.0, default=0.1),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            bos_token_id=bos,
            eos_token_ids=eos,
        )


@dataclass(frozen=True)
class PreprocessorConfig:
    tile_size: int
    max_patches: int
    resize_to_max_canvas: bool
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @classmethod
    def from_dict(cls, raw: dict[str, Any], expected_image_size: int) -> PreprocessorConfig:
        if _require_bool(raw, "do_resize", True) is not True:
            raise ValueError("Llama 4 preprocessor requires do_resize=true")
        if _require_bool(raw, "do_rescale", True) is not True:
            raise ValueError("Llama 4 preprocessor requires do_rescale=true")
        if _require_bool(raw, "do_normalize", True) is not True:
            raise ValueError("Llama 4 preprocessor requires do_normalize=true")
        if _require_bool(raw, "do_convert_rgb", True) is not True:
            raise ValueError("Llama 4 preprocessor requires do_convert_rgb=true")
        if _require_int(raw, "resample", default=2) != 2:
            raise ValueError("Llama 4 preprocessor requires BILINEAR resampling (resample=2)")
        size = raw.get("size")
        if not isinstance(size, dict):
            raise ValueError("Llama 4 preprocessor size must be a {height, width} object")
        height = _require_int(size, "height", min_value=1)
        width = _require_int(size, "width", min_value=1)
        if height != width or height != expected_image_size:
            raise ValueError("Llama 4 preprocessor size must match vision_config.image_size")
        max_patches = _require_int(raw, "max_patches", min_value=1, max_value=64, default=16)
        resize_to_max_canvas = _require_bool(raw, "resize_to_max_canvas", False)
        rescale_factor = _require_float(
            raw, "rescale_factor", exclusive_min=0.0, default=1.0 / 255.0
        )
        mean = raw.get("image_mean", [0.5, 0.5, 0.5])
        std = raw.get("image_std", [0.5, 0.5, 0.5])
        if (
            not isinstance(mean, list)
            or len(mean) != 3
            or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in mean)
        ):
            raise ValueError("Llama 4 preprocessor image_mean must contain 3 finite numbers")
        if (
            not isinstance(std, list)
            or len(std) != 3
            or any(
                type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) <= 0.0
                for v in std
            )
        ):
            raise ValueError(
                "Llama 4 preprocessor image_std must contain 3 positive finite numbers"
            )
        mean_t = (float(mean[0]), float(mean[1]), float(mean[2]))
        std_t = (float(std[0]), float(std[1]), float(std[2]))
        _validate_bf16_normalization(rescale_factor, mean_t, std_t)
        return cls(
            tile_size=height,
            max_patches=max_patches,
            resize_to_max_canvas=resize_to_max_canvas,
            rescale_factor=rescale_factor,
            image_mean=mean_t,
            image_std=std_t,
        )


def _to_fp32(value: float) -> float:
    import struct

    if not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
        return math.nan
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _round_bf16(value: float) -> float:
    import struct

    f32 = _to_fp32(value)
    if not math.isfinite(f32):
        return math.nan
    bits = struct.unpack("<I", struct.pack("<f", f32))[0]
    lsb = (bits >> 16) & 1
    rounded = ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", rounded << 16))[0]


def _validate_bf16_normalization(
    rescale_factor: float,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> None:
    rf32 = _to_fp32(rescale_factor)
    if not math.isfinite(rf32) or rf32 <= 0.0:
        raise ValueError("Llama 4 rescale_factor must be positive and finite in FP32")
    for c in range(3):
        m32 = _to_fp32(mean[c])
        s32 = _to_fp32(std[c])
        if not math.isfinite(m32) or not math.isfinite(s32) or s32 <= 0.0:
            raise ValueError("Llama 4 image_mean/image_std must be finite and positive in FP32")
        m_bf16 = _round_bf16(m32)
        s_bf16 = _round_bf16(s32)
        if not math.isfinite(m_bf16) or not math.isfinite(s_bf16) or s_bf16 <= 0.0:
            raise ValueError("Llama 4 image_mean/image_std must stay finite and positive in BF16")
        for px in (0.0, 255.0):
            rescaled = _round_bf16(_to_fp32(_round_bf16(px) * rf32))
            centered = _round_bf16(_to_fp32(rescaled - m_bf16))
            normed = _round_bf16(_to_fp32(centered / s_bf16))
            if not math.isfinite(normed):
                raise ValueError("Llama 4 BF16 pixel normalization produces non-finite values")


@dataclass(frozen=True)
class Llama4Config:
    boi_token_index: int
    eoi_token_index: int
    image_token_index: int
    text: TextConfig
    vision: VisionConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Llama4Config:
        if _require_str(raw, "model_type") != "llama4":
            raise ValueError("Expected config.json with model_type='llama4'")
        architectures = raw.get("architectures")
        if (
            not isinstance(architectures, list)
            or "Llama4ForConditionalGeneration" not in architectures
        ):
            raise ValueError("Expected Llama4ForConditionalGeneration in config.json architectures")
        if _require_bool(raw, "tie_word_embeddings", False):
            raise ValueError("Llama 4 does not support tie_word_embeddings=true")
        raw_text = raw.get("text_config")
        raw_vision = raw.get("vision_config")
        if not isinstance(raw_text, dict) or not isinstance(raw_vision, dict):
            raise ValueError(
                "Llama 4 config.json must define text_config and vision_config objects"
            )
        text = TextConfig.from_dict(raw_text)
        vision = VisionConfig.from_dict(raw_vision)
        boi = _require_int(
            raw, "boi_token_index", min_value=0, max_value=text.vocab_size - 1, default=200080
        )
        eoi = _require_int(
            raw, "eoi_token_index", min_value=0, max_value=text.vocab_size - 1, default=200081
        )
        image_tok = _require_int(
            raw, "image_token_index", min_value=0, max_value=text.vocab_size - 1, default=200092
        )
        return cls(
            boi_token_index=boi,
            eoi_token_index=eoi,
            image_token_index=image_tok,
            text=text,
            vision=vision,
        )

    def capacity(self, requested: int | None) -> int:
        upper = min(self.text.max_position_embeddings, MAX_SUPPORTED_SEQUENCE_LENGTH)
        value = min(DEFAULT_MAX_SEQUENCE_LENGTH, upper) if requested is None else requested
        if type(value) is not int or not 2 <= value <= upper:
            raise ValueError(f"max_sequence_length must be an integer in [2, {upper}]")
        return value

    def stage_ranges(self, stage_layers: int = DEFAULT_STAGE_LAYERS) -> list[tuple[int, int]]:
        if stage_layers <= 0:
            raise ValueError("stage_layers must be positive")
        return [
            (start, min(start + stage_layers, self.text.num_hidden_layers))
            for start in range(0, self.text.num_hidden_layers, stage_layers)
        ]

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        t = self.text
        v = self.vision
        shapes: dict[str, tuple[int, ...]] = {
            "language_model.model.embed_tokens.weight": (t.vocab_size, t.hidden_size),
            "language_model.model.norm.weight": (t.hidden_size,),
            "language_model.lm_head.weight": (t.vocab_size, t.hidden_size),
            "multi_modal_projector.linear_1.weight": (t.hidden_size, v.vision_output_dim),
            "vision_model.class_embedding": (v.hidden_size,),
            "vision_model.positional_embedding_vlm": (v.num_patches + 1, v.hidden_size),
            "vision_model.patch_embedding.linear.weight": (
                v.hidden_size,
                v.num_channels * v.patch_size * v.patch_size,
            ),
            "vision_model.layernorm_pre.weight": (v.hidden_size,),
            "vision_model.layernorm_pre.bias": (v.hidden_size,),
            "vision_model.layernorm_post.weight": (v.hidden_size,),
            "vision_model.layernorm_post.bias": (v.hidden_size,),
            "vision_model.vision_adapter.mlp.fc1.weight": (
                v.projector_input_dim,
                v.intermediate_size,
            ),
            "vision_model.vision_adapter.mlp.fc2.weight": (
                v.projector_output_dim,
                v.projector_output_dim,
            ),
        }
        for i in range(v.num_hidden_layers):
            p = f"vision_model.model.layers.{i}"
            shapes[f"{p}.input_layernorm.weight"] = (v.hidden_size,)
            shapes[f"{p}.input_layernorm.bias"] = (v.hidden_size,)
            shapes[f"{p}.post_attention_layernorm.weight"] = (v.hidden_size,)
            shapes[f"{p}.post_attention_layernorm.bias"] = (v.hidden_size,)
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                shapes[f"{p}.self_attn.{proj}.weight"] = (v.hidden_size, v.hidden_size)
                shapes[f"{p}.self_attn.{proj}.bias"] = (v.hidden_size,)
            shapes[f"{p}.mlp.fc1.weight"] = (v.intermediate_size, v.hidden_size)
            shapes[f"{p}.mlp.fc1.bias"] = (v.intermediate_size,)
            shapes[f"{p}.mlp.fc2.weight"] = (v.hidden_size, v.intermediate_size)
            shapes[f"{p}.mlp.fc2.bias"] = (v.hidden_size,)

        moe_set = set(t.moe_layers)
        for i in range(t.num_hidden_layers):
            p = f"language_model.model.layers.{i}"
            shapes[f"{p}.input_layernorm.weight"] = (t.hidden_size,)
            shapes[f"{p}.post_attention_layernorm.weight"] = (t.hidden_size,)
            shapes[f"{p}.self_attn.q_proj.weight"] = (t.query_width, t.hidden_size)
            shapes[f"{p}.self_attn.k_proj.weight"] = (t.kv_width, t.hidden_size)
            shapes[f"{p}.self_attn.v_proj.weight"] = (t.kv_width, t.hidden_size)
            shapes[f"{p}.self_attn.o_proj.weight"] = (t.hidden_size, t.query_width)
            if i in moe_set:
                shapes[f"{p}.feed_forward.router.weight"] = (t.num_local_experts, t.hidden_size)
                shapes[f"{p}.feed_forward.experts.gate_up_proj"] = (
                    t.num_local_experts,
                    t.hidden_size,
                    2 * t.intermediate_size,
                )
                shapes[f"{p}.feed_forward.experts.down_proj"] = (
                    t.num_local_experts,
                    t.intermediate_size,
                    t.hidden_size,
                )
                shapes[f"{p}.feed_forward.shared_expert.gate_proj.weight"] = (
                    t.intermediate_size,
                    t.hidden_size,
                )
                shapes[f"{p}.feed_forward.shared_expert.up_proj.weight"] = (
                    t.intermediate_size,
                    t.hidden_size,
                )
                shapes[f"{p}.feed_forward.shared_expert.down_proj.weight"] = (
                    t.hidden_size,
                    t.intermediate_size,
                )
            else:
                shapes[f"{p}.feed_forward.gate_proj.weight"] = (
                    t.intermediate_size_mlp,
                    t.hidden_size,
                )
                shapes[f"{p}.feed_forward.up_proj.weight"] = (
                    t.intermediate_size_mlp,
                    t.hidden_size,
                )
                shapes[f"{p}.feed_forward.down_proj.weight"] = (
                    t.hidden_size,
                    t.intermediate_size_mlp,
                )
        return shapes
