# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration loading and validation for Inkling 2 Loop checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
from typing import Any


_HF_REPO_DIR_RE = re.compile(r"models--[A-Za-z0-9_.-]+--[A-Za-z0-9_.-]+")
_HF_REV_RE = re.compile(r"[0-9a-f]{40}")
_HF_BLOB_RE = re.compile(r"[0-9a-f]{40,64}")


def _is_canonical_hf_cache_blob_link(root: Path, candidate: Path, resolved: Path) -> bool:
    """Return True iff candidate is a canonical HF cache snapshot symlink to a hex blob."""
    if not candidate.is_symlink():
        return False
    if (
        root.is_symlink()
        or root.parent.is_symlink()
        or root.parent.name != "snapshots"
        or _HF_REV_RE.fullmatch(root.name) is None
    ):
        return False
    repo_dir = root.parent.parent
    if repo_dir.is_symlink() or _HF_REPO_DIR_RE.fullmatch(repo_dir.name) is None:
        return False
    blobs_dir = repo_dir / "blobs"
    if blobs_dir.is_symlink() or not blobs_dir.is_dir():
        return False
    link_target = candidate.readlink()
    direct = candidate.parent / link_target
    if _HF_BLOB_RE.fullmatch(direct.name) is None:
        return False
    try:
        blobs_resolved = blobs_dir.resolve(strict=True)
        if direct.parent.resolve(strict=True) != blobs_resolved:
            return False
        blob_path = blobs_dir / direct.name
        if not blob_path.is_symlink():
            return resolved == blob_path.resolve(strict=True)
        # Modern huggingface_hub deduplicates large blobs via
        # repo_dir/blobs/<hex> -> ../../blobs/<2-hex>/<hex> under hub_dir/blobs/.
        hub_blobs = repo_dir.parent / "blobs"
        if hub_blobs.is_symlink() or not hub_blobs.is_dir():
            return False
        hop2 = blob_path.parent / blob_path.readlink()
        if _HF_BLOB_RE.fullmatch(hop2.name) is None:
            return False
        prefix_dir = hub_blobs / hop2.name[:2]
        if prefix_dir.is_symlink() or not prefix_dir.is_dir():
            return False
        if hop2.parent.resolve(strict=True) != prefix_dir.resolve(strict=True):
            return False
        final_blob = prefix_dir / hop2.name
        if final_blob.is_symlink():
            return False
        return resolved == final_blob.resolve(strict=True)
    except OSError:
        return False


def resolve_contained_checkpoint_file(model_dir: Path, filename: str) -> Path | None:
    """Resolve a plain filename inside model_dir, allowing only checkpoint or canonical HF cache blobs."""
    if (
        type(filename) is not str
        or not filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or Path(filename).is_absolute()
        or Path(filename).name != filename
        or filename in (".", "..")
    ):
        raise ValueError(f"Unsafe checkpoint filename {filename!r}")
    candidate = model_dir / filename
    if not candidate.exists() and not candidate.is_symlink():
        return None
    root = model_dir.resolve(strict=True)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) and not _is_canonical_hf_cache_blob_link(
        root, candidate, resolved
    ):
        raise ValueError(f"Checkpoint file '{filename}' resolves outside checkpoint directory")
    if not resolved.is_file():
        return None
    return resolved


def load_json_strict_bytes(raw: bytes, label: Path | str) -> dict[str, Any]:
    """Parse a JSON object from raw UTF-8 bytes while rejecting NaN/Infinity and duplicate keys."""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {token!r} in {label}")

    def _check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"Duplicate JSON key {key!r} in {label}")
            out[key] = value
        return out

    data = json.loads(
        raw.decode("utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_check_pairs,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {label}")
    return data


def load_json_strict(path: Path) -> dict[str, Any]:
    """Load a JSON object while rejecting NaN/Infinity literals and duplicate keys."""
    return load_json_strict_bytes(path.read_bytes(), path)


def _req_int(
    d: dict[str, Any], key: str, default: int | None = None, *, low: int = 1, high: int = 10_000_000
) -> int:
    val = d.get(key, default)
    if type(val) is not int or not low <= val <= high:
        raise ValueError(
            f"Invalid integer config field {key!r}: {val!r} (expected [{low}, {high}])"
        )
    return val


def _req_float(
    d: dict[str, Any],
    key: str,
    default: float | None = None,
    *,
    positive: bool = False,
    non_negative: bool = False,
    fp32: bool = True,
) -> float:
    val = d.get(key, default)
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f"Invalid float config field {key!r}: {val!r}")
    out = float(val)
    if positive and out <= 0.0:
        raise ValueError(f"Config field {key!r} must be positive, got {out!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"Config field {key!r} must be non-negative, got {out!r}")
    if fp32:
        f32 = _to_fp32(out, key)
        if positive and f32 <= 0.0:
            raise ValueError(f"Config field {key!r} underflows to non-positive in FP32: {out!r}")
        if non_negative and f32 < 0.0:
            raise ValueError(f"Config field {key!r} is negative in FP32: {out!r}")
    return out


def _req_alias_int(
    d: dict[str, Any],
    primary: str,
    alias: str,
    default: int,
    *,
    low: int = 1,
    high: int = 10_000_000,
) -> int:
    has_p = primary in d
    has_a = alias in d
    if has_p and has_a:
        vp = _req_int(d, primary, low=low, high=high)
        va = _req_int(d, alias, low=low, high=high)
        if vp != va:
            raise ValueError(f"Conflicting config fields {primary!r}={vp} and {alias!r}={va}")
        return vp
    if has_p:
        return _req_int(d, primary, low=low, high=high)
    if has_a:
        return _req_int(d, alias, low=low, high=high)
    return _req_int(d, primary, default, low=low, high=high)


def _req_alias_float(
    d: dict[str, Any],
    primary: str,
    alias: str,
    default: float,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    has_p = primary in d
    has_a = alias in d
    if has_p and has_a:
        vp = _req_float(d, primary, positive=positive, non_negative=non_negative)
        va = _req_float(d, alias, positive=positive, non_negative=non_negative)
        if vp != va:
            raise ValueError(f"Conflicting config fields {primary!r}={vp} and {alias!r}={va}")
        return vp
    if has_p:
        return _req_float(d, primary, positive=positive, non_negative=non_negative)
    if has_a:
        return _req_float(d, alias, positive=positive, non_negative=non_negative)
    return _req_float(d, primary, default, positive=positive, non_negative=non_negative)


def _req_bool(d: dict[str, Any], key: str, default: bool) -> bool:
    val = d.get(key, default)
    if type(val) is not bool:
        raise ValueError(f"Invalid boolean config field {key!r}: {val!r}")
    return val


def _req_float_triplet(
    d: dict[str, Any], key: str, default: tuple[float, float, float], *, positive: bool = False
) -> tuple[float, float, float]:
    raw = d.get(key, list(default))
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Config field {key!r} must be a 3-element list, got {raw!r}")
    vals: list[float] = []
    for item in raw:
        if type(item) not in (int, float) or not math.isfinite(float(item)):
            raise ValueError(f"Invalid float in {key!r}: {item!r}")
        f = float(item)
        if positive and f <= 0.0:
            raise ValueError(f"Config field {key!r} entries must be positive, got {f!r}")
        vals.append(f)
    return (vals[0], vals[1], vals[2])


_FLT_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


def _to_fp32(val: float, name: str) -> float:
    if not math.isfinite(val) or abs(val) > _FLT_MAX:
        raise ValueError(f"Config field {name!r} overflows FP32: {val!r}")
    packed = struct.pack("<f", val)
    out = struct.unpack("<f", packed)[0]
    if not math.isfinite(out):
        raise ValueError(f"Config field {name!r} is not finite in FP32: {val!r}")
    return out


def _fp32_to_bf16(val: float, name: str) -> float:
    f32 = _to_fp32(val, name)
    bits = struct.unpack("<I", struct.pack("<f", f32))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    bf16_bits = (bits + rounding_bias) & 0xFFFF0000
    out = struct.unpack("<f", struct.pack("<I", bf16_bits))[0]
    if not math.isfinite(out):
        raise ValueError(f"Config field {name!r} overflows BF16: {val!r}")
    return out


def _validate_fp32_normalization(
    pad_value: float,
    rescale_factor: float,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
) -> None:
    pad32 = _to_fp32(pad_value, "pad_value")
    rf32 = _to_fp32(rescale_factor, "rescale_factor")
    if rf32 <= 0.0:
        raise ValueError(f"rescale_factor underflows to non-positive in FP32: {rescale_factor!r}")
    for c in range(3):
        m32 = _to_fp32(image_mean[c], f"image_mean[{c}]")
        s32 = _to_fp32(image_std[c], f"image_std[{c}]")
        if s32 <= 0.0:
            raise ValueError(f"image_std[{c}] underflows to non-positive in FP32: {image_std[c]!r}")
        endpoints: list[float] = []
        bf16_endpoints: list[float] = []
        for raw in (pad32, 0.0, 255.0):
            scaled = _to_fp32(raw * rf32, "normalized_pixel")
            shifted = _to_fp32(scaled - m32, "normalized_pixel")
            normed = _to_fp32(shifted / s32, "normalized_pixel")
            endpoints.append(normed)
            bf16_endpoints.append(_fp32_to_bf16(normed, "normalized_pixel"))
        if endpoints[1] == endpoints[2]:
            raise ValueError(
                f"FP32 image normalization collapses pixel range [0, 255] on channel {c}"
            )
        if bf16_endpoints[1] == bf16_endpoints[2]:
            raise ValueError(
                f"BF16 image normalization collapses pixel range [0, 255] on channel {c}"
            )


@dataclass(frozen=True)
class Inkling2VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_channels: int
    patch_size: int
    hidden_act: str
    layer_norm_eps: float
    layer_scale_init_value: float
    rope_theta: float
    spatial_merge_size: int
    posemb_grid_size: int
    projection_hidden_dim: int
    projector_bias: bool
    text_hidden_size: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_features(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Inkling2VisionConfig:
        if raw.get("model_type") != "inkling2_vision":
            raise ValueError(f"Unsupported vision_config.model_type: {raw.get('model_type')!r}")
        hidden_size = _req_int(raw, "hidden_size", 1024, low=16, high=16384)
        mlp_ratio = _req_float(raw, "mlp_ratio", 4.0, positive=True)
        if "intermediate_size" in raw:
            intermediate_size = _req_int(raw, "intermediate_size", low=16, high=65536)
        else:
            derived = hidden_size * mlp_ratio
            if not math.isfinite(derived) or derived < 16.0 or derived > 65536.0:
                raise ValueError(
                    f"Derived vision intermediate_size ({derived!r}) out of range [16, 65536]"
                )
            intermediate_size = int(derived)
            if not 16 <= intermediate_size <= 65536:
                raise ValueError(
                    f"Derived vision intermediate_size ({intermediate_size}) out of range [16, 65536]"
                )
        num_layers = _req_int(raw, "num_hidden_layers", 23, low=1, high=128)
        num_heads = _req_int(raw, "num_attention_heads", 16, low=1, high=256)
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"vision hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_heads})"
            )
        head_dim = hidden_size // num_heads
        if head_dim % 4 != 0 or head_dim > 512:
            raise ValueError(
                f"vision head_dim ({head_dim}) must be divisible by 4 and <= 512 for axial 2D RoPE"
            )
        num_channels = _req_int(raw, "num_channels", 3, low=3, high=3)
        patch_size = _req_alias_int(raw, "patch_size", "native_patch_size", 20, low=1, high=128)
        hidden_act = raw.get("hidden_act", "gelu")
        if hidden_act != "gelu":
            raise ValueError(f"Unsupported vision hidden_act: {hidden_act!r} (expected 'gelu')")
        layer_norm_eps = _req_float(raw, "layer_norm_eps", 1e-5, positive=True)
        layer_scale_init_value = _req_float(raw, "layer_scale_init_value", 0.1, non_negative=True)
        if "rope_parameters" in raw:
            rope_params = raw["rope_parameters"]
            if not isinstance(rope_params, dict):
                raise ValueError("vision rope_parameters must be an object")
        else:
            rope_params = {"rope_type": "axial", "rope_theta": 10000.0}
        rope_type = rope_params.get("rope_type", "axial")
        if rope_type != "axial":
            raise ValueError(f"Unsupported vision rope_type: {rope_type!r} (expected 'axial')")
        rope_theta = _req_float(rope_params, "rope_theta", 10000.0, positive=True)
        spatial_merge_size = _req_alias_int(
            raw, "spatial_merge_size", "adapter_merge_size", 2, low=1, high=16
        )
        posemb_grid_size = _req_int(raw, "posemb_grid_size", 32, low=1, high=256)
        # Validate FP32 RoPE inv_freq and angles at the largest supported vision grid.
        spatial_dim = head_dim // 2
        max_grid_pos = max(posemb_grid_size, 4096) * spatial_merge_size
        rope_theta_f32 = _to_fp32(rope_theta, "rope_theta")
        for k in range(spatial_dim // 2):
            exponent = float(2 * k) / float(spatial_dim)
            denom = math.pow(rope_theta_f32, exponent)
            if denom == 0.0 or not math.isfinite(denom):
                raise ValueError(
                    f"vision rope_theta causes invalid RoPE denominator: {rope_theta!r}"
                )
            inv_f32 = _to_fp32(1.0 / denom, "rope_inv_freq")
            _to_fp32(float(max_grid_pos) * inv_f32, "rope_angle")
        projection_hidden_dim = _req_int(raw, "projection_hidden_dim", 4096, low=16, high=65536)
        projector_bias = _req_bool(raw, "projector_bias", False)
        if projector_bias:
            raise ValueError("inkling2_loop vision projector_bias=True is not supported")
        text_hidden_size = _req_int(raw, "text_hidden_size", 2304, low=16, high=32768)
        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_channels=num_channels,
            patch_size=patch_size,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
            layer_scale_init_value=layer_scale_init_value,
            rope_theta=rope_theta,
            spatial_merge_size=spatial_merge_size,
            posemb_grid_size=posemb_grid_size,
            projection_hidden_dim=projection_hidden_dim,
            projector_bias=projector_bias,
            text_hidden_size=text_hidden_size,
        )


@dataclass(frozen=True)
class Inkling2LoopTextConfig:
    vocab_size: int
    unpadded_vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    swa_num_attention_heads: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    sliding_window_size: int
    rel_extent: int
    d_rel: int
    rms_norm_eps: float
    max_position_embeddings: int
    final_logit_softcapping: float
    mlp_gate_softcap: float
    mlp_up_softcap: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    log_scaling_alpha: float
    log_scaling_n_floor: int
    conv_kernel_size: int
    sconv_kernel_size: int
    n_layers_per_attn_res_block: int
    layer_types: tuple[str, ...]
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    routed_scaling_factor: float
    scoring_func: str
    loop_layer_index_start: int
    loop_layer_index_end: int
    loop_num_passes: int
    loop_gate_rank: int
    eos_token_ids: tuple[int, ...]
    pad_token_id: int

    @property
    def num_loop_layers(self) -> int:
        return self.loop_layer_index_end - self.loop_layer_index_start

    @property
    def effective_num_layers(self) -> int:
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    def num_blocks_before_layer(self, layer_idx: int) -> int:
        if layer_idx == 0:
            return 0
        return (
            layer_idx + self.n_layers_per_attn_res_block - 1
        ) // self.n_layers_per_attn_res_block

    def is_block_boundary(self, layer_idx: int) -> bool:
        return layer_idx % self.n_layers_per_attn_res_block == 0

    def is_loop_layer(self, layer_idx: int) -> bool:
        return self.loop_layer_index_start <= layer_idx < self.loop_layer_index_end

    def is_sliding_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "hybrid_sliding"

    def layer_num_heads(self, layer_idx: int) -> int:
        return (
            self.swa_num_attention_heads
            if self.is_sliding_layer(layer_idx)
            else self.num_attention_heads
        )

    def layer_num_kv_heads(self, layer_idx: int) -> int:
        return (
            self.swa_num_key_value_heads
            if self.is_sliding_layer(layer_idx)
            else self.num_key_value_heads
        )

    def layer_head_dim(self, layer_idx: int) -> int:
        return self.swa_head_dim if self.is_sliding_layer(layer_idx) else self.head_dim

    def layer_rel_extent(self, layer_idx: int) -> int:
        return self.sliding_window_size if self.is_sliding_layer(layer_idx) else self.rel_extent

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any], generation_cfg: dict[str, Any] | None = None
    ) -> Inkling2LoopTextConfig:
        if raw.get("model_type") != "inkling2_loop_text":
            raise ValueError(f"Unsupported text_config.model_type: {raw.get('model_type')!r}")
        if _req_bool(raw, "tie_word_embeddings", False):
            raise ValueError("inkling2_loop does not support tie_word_embeddings=True")
        if _req_bool(raw, "variable_loop", False):
            raise ValueError("inkling2_loop does not support variable_loop=True")
        if _req_bool(raw, "q_bias", False) or _req_bool(raw, "o_bias", False):
            raise ValueError("inkling2_loop does not support q_bias=True or o_bias=True")
        if "use_gate_bias" in raw and raw["use_gate_bias"] is not True:
            raise ValueError("inkling2_loop requires use_gate_bias=True")
        if "attn_res_normalize_values" in raw and raw["attn_res_normalize_values"] is not True:
            raise ValueError("inkling2_loop requires attn_res_normalize_values=True")
        if "use_value_norm_no_gamma" in raw and raw["use_value_norm_no_gamma"] is not True:
            raise ValueError("inkling2_loop requires use_value_norm_no_gamma=True")
        if "n_shared_experts" in raw:
            n_shared = _req_int(raw, "n_shared_experts", low=0, high=0)
            if n_shared != 0:
                raise ValueError(f"inkling2_loop does not support n_shared_experts={n_shared}")

        vocab_size = _req_int(raw, "vocab_size", 201024, low=1, high=2_000_000)
        unpadded_vocab_size = _req_int(raw, "unpadded_vocab_size", 200058, low=1, high=vocab_size)
        hidden_size = _req_int(raw, "hidden_size", 2304, low=32, high=32768)
        num_layers = _req_int(raw, "num_hidden_layers", 24, low=1, high=256)
        num_heads = _req_int(raw, "num_attention_heads", 24, low=1, high=256)
        num_kv_heads = _req_int(raw, "num_key_value_heads", 8, low=1, high=num_heads)
        head_dim = _req_int(raw, "head_dim", 128, low=16, high=1024)
        swa_num_heads = _req_int(raw, "swa_num_attention_heads", num_heads, low=1, high=256)
        swa_num_kv_heads = _req_int(
            raw, "swa_num_key_value_heads", num_kv_heads, low=1, high=swa_num_heads
        )
        swa_head_dim = _req_int(raw, "swa_head_dim", head_dim, low=16, high=1024)
        if num_heads % num_kv_heads != 0 or swa_num_heads % swa_num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        sliding_window_size = _req_alias_int(
            raw, "sliding_window_size", "sliding_window", 1024, low=1, high=65536
        )
        rel_extent = _req_int(raw, "rel_extent", 1024, low=1, high=65536)
        d_rel = _req_int(raw, "d_rel", 16, low=1, high=512)
        rms_norm_eps = _req_float(raw, "rms_norm_eps", 1e-6, positive=True)
        max_position_embeddings = _req_alias_int(
            raw, "max_position_embeddings", "model_max_length", 262144, low=64, high=4_194_304
        )
        final_logit_softcapping = _req_float(raw, "final_logit_softcapping", 30.0, positive=True)
        mlp_gate_softcap = _req_float(raw, "mlp_gate_softcap", 4.0, positive=True)
        mlp_up_softcap = _req_float(raw, "mlp_up_softcap", 25.0, positive=True)
        qk_l2_clip_threshold = _req_float(
            raw, "qk_l2_clip_threshold", 22.627416997969522, positive=True
        )
        rel_l2_clip_threshold = _req_float(raw, "rel_l2_clip_threshold", 8.0, positive=True)
        log_scaling_alpha = _req_float(raw, "log_scaling_alpha", 0.1, non_negative=True)
        log_scaling_n_floor = _req_int(raw, "log_scaling_n_floor", 8192, low=1, high=4_194_304)
        sconv_kernel_size = _req_alias_int(
            raw, "sconv_kernel_size", "conv_kernel_size", 4, low=2, high=16
        )
        conv_kernel_size = sconv_kernel_size
        n_layers_per_block = _req_int(raw, "n_layers_per_attn_res_block", 6, low=1, high=num_layers)

        derived_from_local: tuple[str, ...] | None = None
        if "local_layer_ids" in raw:
            raw_local = raw["local_layer_ids"]
            if not isinstance(raw_local, list) or not all(type(x) is int for x in raw_local):
                raise ValueError("text_config.local_layer_ids must be a list of integers")
            if len(set(raw_local)) != len(raw_local):
                raise ValueError("text_config.local_layer_ids contains duplicate layer indices")
            for lid in raw_local:
                if not 0 <= lid < num_layers:
                    raise ValueError(f"local_layer_ids entry {lid} outside [0, {num_layers})")
            local_set = set(raw_local)
            derived_from_local = tuple(
                "hybrid_sliding" if i in local_set else "hybrid_full" for i in range(num_layers)
            )

        if "layer_types" in raw and raw["layer_types"] is not None:
            raw_layer_types = raw["layer_types"]
            if not isinstance(raw_layer_types, list) or len(raw_layer_types) != num_layers:
                raise ValueError(
                    "text_config.layer_types must be a list of length num_hidden_layers"
                )
            norm_types: list[str] = []
            for kind in raw_layer_types:
                if kind == "hybrid_sliding":
                    norm_types.append("hybrid_sliding")
                elif kind in ("hybrid_full", "hybrid"):
                    norm_types.append("hybrid_full")
                else:
                    raise ValueError(f"Unsupported inkling2_loop layer type: {kind!r}")
            layer_types = tuple(norm_types)
            if derived_from_local is not None and layer_types != derived_from_local:
                raise ValueError("Conflicting text_config.layer_types and local_layer_ids")
        elif derived_from_local is not None:
            layer_types = derived_from_local
        else:
            full_interval = _req_int(raw, "full_attention_interval", 6, low=1, high=num_layers)
            layer_types = tuple(
                "hybrid_full" if (i + 1) % full_interval == 0 else "hybrid_sliding"
                for i in range(num_layers)
            )

        n_routed_experts = _req_alias_int(
            raw, "n_routed_experts", "num_local_experts", 128, low=1, high=4096
        )
        num_experts_per_tok = _req_int(
            raw, "num_experts_per_tok", 8, low=1, high=min(n_routed_experts, 3840)
        )
        moe_intermediate_size = _req_alias_int(
            raw, "moe_intermediate_size", "intermediate_size", 1152, low=32, high=65536
        )
        routed_scaling_factor = _req_alias_float(
            raw, "route_scale", "routed_scaling_factor", 8.0, positive=True
        )
        scoring_func = raw.get("scoring_func", "sigmoid")
        if scoring_func != "sigmoid":
            raise ValueError(f"Unsupported inkling2_loop scoring_func: {scoring_func!r}")

        loop_cfg: dict[str, Any] = {}
        if "loop_config" in raw:
            if not isinstance(raw["loop_config"], dict):
                raise ValueError("text_config.loop_config must be a JSON object")
            loop_cfg = raw["loop_config"]
            if "is_varloop" in loop_cfg:
                if type(loop_cfg["is_varloop"]) is not bool:
                    raise ValueError(f"Invalid loop_config.is_varloop: {loop_cfg['is_varloop']!r}")
                if loop_cfg["is_varloop"]:
                    raise ValueError("inkling2_loop does not support loop_config.is_varloop=True")
            if "mode" in loop_cfg and loop_cfg["mode"] not in ("fixed", "loop"):
                raise ValueError(f"Unsupported loop_config.mode: {loop_cfg['mode']!r}")

        def _req_loop_int(
            nested_key: str, flat_key: str, default: int, *, low: int, high: int
        ) -> int:
            has_n = nested_key in loop_cfg
            has_f = flat_key in raw
            if has_n and has_f:
                vn = _req_int(loop_cfg, nested_key, low=low, high=high)
                vf = _req_int(raw, flat_key, low=low, high=high)
                if vn != vf:
                    raise ValueError(
                        f"Conflicting loop_config.{nested_key}={vn} and {flat_key}={vf}"
                    )
                return vn
            if has_n:
                return _req_int(loop_cfg, nested_key, low=low, high=high)
            if has_f:
                return _req_int(raw, flat_key, low=low, high=high)
            return _req_int(raw, flat_key, default, low=low, high=high)

        loop_start = _req_loop_int(
            "core_start", "loop_layer_index_start", 6, low=1, high=num_layers - 1
        )
        loop_end = _req_loop_int(
            "core_end", "loop_layer_index_end", 18, low=loop_start + 1, high=num_layers
        )
        loop_num_passes = _req_loop_int("num_passes", "loop_num_passes", 3, low=2, high=16)
        loop_gate_rank = _req_loop_int("gate_rank", "loop_gate_rank", 64, low=1, high=4096)
        if loop_start % n_layers_per_block != 0 or loop_end % n_layers_per_block != 0:
            raise ValueError(
                "loop_layer_index_start and loop_layer_index_end must align with n_layers_per_attn_res_block"
            )
        if (loop_end - loop_start) <= n_layers_per_block:
            raise ValueError(
                "loop span must cover more than one attention-residual block for cross-pass messages"
            )

        def _parse_eos_ids(eos_source: Any, label: str) -> tuple[int, ...]:
            if type(eos_source) is int:
                eos_list = [eos_source]
            elif (
                isinstance(eos_source, list)
                and eos_source
                and all(type(x) is int for x in eos_source)
            ):
                if len(set(eos_source)) != len(eos_source):
                    raise ValueError(f"Duplicate entries in {label}: {eos_source!r}")
                eos_list = list(eos_source)
            else:
                raise ValueError(f"Invalid {label}: {eos_source!r}")
            for eid in eos_list:
                if not 0 <= eid < unpadded_vocab_size:
                    raise ValueError(f"{label} {eid} outside [0, {unpadded_vocab_size})")
            return tuple(eos_list)

        raw_eos = (
            _parse_eos_ids(raw["eos_token_id"], "eos_token_id") if "eos_token_id" in raw else None
        )
        gen_eos = (
            _parse_eos_ids(generation_cfg["eos_token_id"], "generation_config.eos_token_id")
            if generation_cfg is not None and "eos_token_id" in generation_cfg
            else None
        )
        eos_list = list(
            gen_eos
            if gen_eos is not None
            else (raw_eos if raw_eos is not None else _parse_eos_ids(200006, "eos_token_id"))
        )

        def _parse_pad_id(pad_val: Any, label: str) -> int:
            if type(pad_val) is not int or not 0 <= pad_val < unpadded_vocab_size:
                raise ValueError(f"Invalid {label}: {pad_val!r}")
            return pad_val

        raw_pad = (
            _parse_pad_id(raw["pad_token_id"], "pad_token_id") if "pad_token_id" in raw else None
        )
        gen_pad = (
            _parse_pad_id(generation_cfg["pad_token_id"], "generation_config.pad_token_id")
            if generation_cfg is not None and "pad_token_id" in generation_cfg
            else None
        )
        pad_source = (
            gen_pad
            if gen_pad is not None
            else (raw_pad if raw_pad is not None else _parse_pad_id(199999, "pad_token_id"))
        )

        return cls(
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded_vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            swa_num_attention_heads=swa_num_heads,
            swa_num_key_value_heads=swa_num_kv_heads,
            swa_head_dim=swa_head_dim,
            sliding_window_size=sliding_window_size,
            rel_extent=rel_extent,
            d_rel=d_rel,
            rms_norm_eps=rms_norm_eps,
            max_position_embeddings=max_position_embeddings,
            final_logit_softcapping=final_logit_softcapping,
            mlp_gate_softcap=mlp_gate_softcap,
            mlp_up_softcap=mlp_up_softcap,
            qk_l2_clip_threshold=qk_l2_clip_threshold,
            rel_l2_clip_threshold=rel_l2_clip_threshold,
            log_scaling_alpha=log_scaling_alpha,
            log_scaling_n_floor=log_scaling_n_floor,
            conv_kernel_size=conv_kernel_size,
            sconv_kernel_size=sconv_kernel_size,
            n_layers_per_attn_res_block=n_layers_per_block,
            layer_types=layer_types,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            routed_scaling_factor=routed_scaling_factor,
            scoring_func=scoring_func,
            loop_layer_index_start=loop_start,
            loop_layer_index_end=loop_end,
            loop_num_passes=loop_num_passes,
            loop_gate_rank=loop_gate_rank,
            eos_token_ids=tuple(eos_list),
            pad_token_id=pad_source,
        )


@dataclass(frozen=True)
class Inkling2ImageProcessorConfig:
    patch_size: int
    spatial_merge_size: int
    tile_height: int
    tile_width: int
    pad_value: float
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @property
    def factor(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @classmethod
    def from_dir(
        cls, model_dir: Path, vision: Inkling2VisionConfig
    ) -> Inkling2ImageProcessorConfig:
        raw: dict[str, Any] = {}
        proc_path = resolve_contained_checkpoint_file(model_dir, "processor_config.json")
        has_primary_image_processor = False
        if proc_path is not None:
            proc = load_json_strict(proc_path)
            if "image_processor" in proc:
                if not isinstance(proc["image_processor"], dict):
                    raise ValueError("processor_config.json image_processor must be a JSON object")
                raw = proc["image_processor"]
                has_primary_image_processor = True
        if not has_primary_image_processor:
            preproc_path = resolve_contained_checkpoint_file(model_dir, "preprocessor_config.json")
            if preproc_path is not None:
                raw = load_json_strict(preproc_path)

        for flag in ("do_resize", "do_rescale", "do_normalize"):
            if flag in raw and type(raw[flag]) is not bool:
                raise ValueError(f"image_processor.{flag} must be a boolean")
        if raw.get("do_resize") is True:
            raise ValueError("inkling2_loop image processor expects do_resize=False")
        if raw.get("do_rescale") is False or raw.get("do_normalize") is False:
            raise ValueError(
                "inkling2_loop image processor requires do_rescale=True and do_normalize=True"
            )

        default_tile = vision.patch_size * vision.spatial_merge_size
        if "size" in raw:
            size = raw["size"]
            if not isinstance(size, dict):
                raise ValueError("image_processor.size must be a JSON object")
        else:
            size = {}
        tile_height = _req_int(size, "height", default_tile, low=1, high=1024)
        tile_width = _req_int(size, "width", default_tile, low=1, high=1024)
        if tile_height != default_tile or tile_width != default_tile:
            raise ValueError(
                f"Image processor tile size ({tile_height}, {tile_width}) disagrees with "
                f"patch_size * spatial_merge_size ({default_tile})"
            )

        rescale_factor = _req_float(raw, "rescale_factor", 1.0 / 255.0, positive=True)
        image_mean = _req_float_triplet(raw, "image_mean", (0.5, 0.5, 0.5))
        image_std = _req_float_triplet(raw, "image_std", (0.5, 0.5, 0.5), positive=True)
        pad_value = -1.0
        _validate_fp32_normalization(pad_value, rescale_factor, image_mean, image_std)
        return cls(
            patch_size=vision.patch_size,
            spatial_merge_size=vision.spatial_merge_size,
            tile_height=tile_height,
            tile_width=tile_width,
            pad_value=pad_value,
            rescale_factor=rescale_factor,
            image_mean=image_mean,
            image_std=image_std,
        )


@dataclass(frozen=True)
class Inkling2LoopConfig:
    text: Inkling2LoopTextConfig
    vision: Inkling2VisionConfig
    image_processor: Inkling2ImageProcessorConfig
    image_token_id: int

    @classmethod
    def from_dir(cls, model_dir: Path) -> Inkling2LoopConfig:
        cfg_path = resolve_contained_checkpoint_file(model_dir, "config.json")
        if cfg_path is None:
            raise ValueError(f"Missing config.json in {model_dir}")
        raw = load_json_strict(cfg_path)
        if raw.get("model_type") != "inkling2_loop":
            raise ValueError(f"Expected model_type='inkling2_loop', got {raw.get('model_type')!r}")
        qc = raw.get("quantization_config")
        if qc is not None:
            if not (
                isinstance(qc, dict)
                and qc.get("quant_method") == "modelopt"
                and qc.get("quant_algo") == "NVFP4"
            ):
                raise ValueError(f"inkling2_loop does not support quantization_config={qc!r}")

        gen_path = resolve_contained_checkpoint_file(model_dir, "generation_config.json")
        gen_cfg = load_json_strict(gen_path) if gen_path is not None else None

        text_raw = raw.get("text_config")
        vision_raw = raw.get("vision_config")
        if not isinstance(text_raw, dict) or not isinstance(vision_raw, dict):
            raise ValueError("inkling2_loop config.json must include text_config and vision_config")

        text = Inkling2LoopTextConfig.from_dict(text_raw, gen_cfg)
        vision = Inkling2VisionConfig.from_dict(vision_raw)
        if vision.text_hidden_size != text.hidden_size:
            raise ValueError(
                f"vision_config.text_hidden_size ({vision.text_hidden_size}) != text_config.hidden_size ({text.hidden_size})"
            )
        image_token_id = _req_int(
            raw, "image_token_id", 200054, low=0, high=text.unpadded_vocab_size - 1
        )
        image_processor = Inkling2ImageProcessorConfig.from_dir(model_dir, vision)
        return cls(
            text=text,
            vision=vision,
            image_processor=image_processor,
            image_token_id=image_token_id,
        )
