# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors header and weight validation for NeoMME checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any

from .config import (
    NeoMMEModelConfig,
    _reject_duplicate_keys,
    read_json_object,
    validate_snapshot_file_path,
)

if TYPE_CHECKING:
    import numpy as np

_ALLOWED_DTYPES = frozenset({"BF16", "F16", "F32"})
_FP16_MAX = 65504.0
# IEEE bfloat16 max finite is 0x1.fe0000p+127; values >= 0x1.ff0000p+127 round to Inf in BF16.
_BF16_ROUND_INF_THRESHOLD = float.fromhex("0x1.ff0000p+127")


def _read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    size = path.stat().st_size
    if size < 8:
        raise ValueError(f"truncated safetensors file: {path}")
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > min(size - 8, 64 * 1024 * 1024):
            raise ValueError(f"invalid safetensors header length {header_len} in {path}")
        raw_header = handle.read(header_len)
    if b"\x00" in raw_header:
        raise ValueError(f"safetensors header contains NUL bytes: {path}")
    try:
        header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid safetensors header in {path}: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header must be an object: {path}")
    tensors: dict[str, dict[str, Any]] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"invalid tensor descriptor for {key!r} in {path}")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in _ALLOWED_DTYPES:
            raise ValueError(f"unsupported safetensors dtype {dtype!r} for {key!r}")
        if not isinstance(shape, list) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in shape
        ):
            raise ValueError(f"invalid tensor shape {shape!r} for {key!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in offsets)
            or offsets[0] > offsets[1]
            or 8 + header_len + offsets[1] > size
        ):
            raise ValueError(f"invalid data_offsets for {key!r} in {path}")
        tensors[key] = {"dtype": dtype, "shape": tuple(shape)}
    return tensors


def _validate_snapshot_weight_path(model_dir: Path, rel_name: str) -> Path:
    return validate_snapshot_file_path(model_dir, rel_name, "safetensors file")


def _resolve_shard_map(model_dir: Path) -> dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        index_obj = read_json_object(
            index_path, "model.safetensors.index.json", model_dir=model_dir
        )
        weight_map = index_obj.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json weight_map must be a non-empty object")
        shard_files: set[Path] = set()
        key_to_shard: dict[str, Path] = {}
        for key, rel in weight_map.items():
            if not isinstance(key, str) or not isinstance(rel, str) or not rel:
                raise ValueError("invalid entry in model.safetensors.index.json weight_map")
            shard = _validate_snapshot_weight_path(model_dir, rel)
            shard_files.add(shard)
            key_to_shard[key] = shard
        discovered: dict[str, Path] = {}
        for shard in sorted(shard_files):
            hdr = _read_safetensors_header(shard)
            for tkey in hdr:
                if tkey in discovered:
                    raise ValueError(f"duplicate tensor {tkey!r} across safetensors shards")
                discovered[tkey] = shard
        if discovered != key_to_shard:
            raise ValueError("model.safetensors.index.json weight_map disagrees with shard headers")
        return key_to_shard

    if single_path.is_file():
        resolved = _validate_snapshot_weight_path(model_dir, "model.safetensors")
        hdr = _read_safetensors_header(resolved)
        return {tkey: resolved for tkey in hdr}

    raise ValueError(f"no model.safetensors or model.safetensors.index.json in {model_dir}")


def expected_backbone_shapes(cfg: NeoMMEModelConfig) -> dict[str, tuple[int, ...]]:
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "embed_tokens.word_embeddings.weight": (cfg.vocab_size, cfg.embedding_rank),
        "embed_tokens.embedding_projection.weight": (cfg.hidden_size, cfg.embedding_rank),
        "patch_embeddings.norm.weight": (cfg.patch_dim,),
        "patch_embeddings.norm.bias": (cfg.patch_dim,),
        "patch_embeddings.up_proj.weight": (cfg.hidden_size * 2, cfg.patch_dim),
        "patch_embeddings.down_proj.weight": (cfg.hidden_size, cfg.hidden_size * 2),
        "patch_embeddings.down_proj.bias": (cfg.hidden_size,),
        "value_embeddings.weight": (cfg.vocab_size, kv_width),
    }
    for idx in range(cfg.num_hidden_layers):
        p = f"layers.{idx}."
        shapes[f"{p}lambdas"] = (2,)
        shapes[f"{p}self_attn.q_proj.weight"] = (q_width, cfg.hidden_size)
        shapes[f"{p}self_attn.k_proj.weight"] = (kv_width, cfg.hidden_size)
        shapes[f"{p}self_attn.v_proj.weight"] = (kv_width, cfg.hidden_size)
        shapes[f"{p}self_attn.exclusive_self_attention.alpha"] = (cfg.num_attention_heads,)
        shapes[f"{p}self_attn.output_projection.gate_proj.weight"] = (q_width, cfg.hidden_size)
        shapes[f"{p}self_attn.output_projection.o_proj.weight"] = (cfg.hidden_size, q_width)
        if cfg.attention_bias:
            shapes[f"{p}self_attn.q_proj.bias"] = (q_width,)
            shapes[f"{p}self_attn.k_proj.bias"] = (kv_width,)
            shapes[f"{p}self_attn.v_proj.bias"] = (kv_width,)
            shapes[f"{p}self_attn.output_projection.o_proj.bias"] = (cfg.hidden_size,)
        shapes[f"{p}mlp.up_proj.weight"] = (cfg.intermediate_size, cfg.hidden_size)
        shapes[f"{p}mlp.down_proj.weight"] = (cfg.hidden_size, cfg.intermediate_size)
        if cfg.mlp_bias:
            shapes[f"{p}mlp.up_proj.bias"] = (cfg.intermediate_size,)
            shapes[f"{p}mlp.down_proj.bias"] = (cfg.hidden_size,)
    return shapes


def load_validated_weights(
    model_dir: Path, cfg: NeoMMEModelConfig, precision: str
) -> dict[str, np.ndarray]:
    import numpy as np
    from safetensors import safe_open

    shard_map = _resolve_shard_map(model_dir)
    headers_by_shard: dict[Path, dict[str, dict[str, Any]]] = {}
    for shard in sorted(set(shard_map.values())):
        headers_by_shard[shard] = _read_safetensors_header(shard)

    all_keys = set(shard_map.keys())
    has_model_prefix = any(k.startswith("model.") for k in all_keys)
    prefix = "model." if has_model_prefix else ""

    backbone_expected = expected_backbone_shapes(cfg)
    expected_full: dict[str, tuple[str, tuple[int, ...]]] = {
        f"{prefix}{canon}": (canon, shape) for canon, shape in backbone_expected.items()
    }

    optional_mlm = {
        "unembedding_projection.weight": (cfg.hidden_size, cfg.embedding_rank),
        "lm_head.weight": (cfg.vocab_size, cfg.embedding_rank),
    }
    present_mlm: dict[str, str] = {}
    for mlm_key, mlm_shape in optional_mlm.items():
        if mlm_key in all_keys:
            expected_full[mlm_key] = (mlm_key, mlm_shape)
            present_mlm[mlm_key] = mlm_key

    if "NeoMMEForMaskedLM" in cfg.architectures and not cfg.tie_word_embeddings:
        missing_untied = sorted(set(optional_mlm.keys()) - set(present_mlm.keys()))
        if missing_untied:
            raise ValueError(
                f"NeoMMEForMaskedLM with tie_word_embeddings=false is missing {missing_untied}"
            )
    if not cfg.has_mlm_head and present_mlm:
        raise ValueError(
            f"unexpected MLM head weights in encoder-only checkpoint: {sorted(present_mlm)}"
        )

    missing = sorted(set(expected_full.keys()) - all_keys)
    unexpected = sorted(all_keys - set(expected_full.keys()))
    if missing:
        raise ValueError(f"checkpoint is missing expected NeoMME tensors: {missing[:8]}")
    if unexpected:
        raise ValueError(f"checkpoint has unexpected tensors: {unexpected[:8]}")

    for raw_key, (_canon, exp_shape) in expected_full.items():
        actual_shape = headers_by_shard[shard_map[raw_key]][raw_key]["shape"]
        if actual_shape != exp_shape:
            raise ValueError(
                f"tensor {raw_key!r} shape {actual_shape} disagrees with config {exp_shape}"
            )

    import torch

    loaded: dict[str, np.ndarray] = {}
    for shard in sorted(headers_by_shard.keys()):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for raw_key in headers_by_shard[shard]:
                canon_key = expected_full[raw_key][0]
                tensor = handle.get_tensor(raw_key)
                arr = np.ascontiguousarray(tensor.to(dtype=torch.float32).numpy(), dtype=np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"checkpoint tensor {raw_key!r} contains NaN or Inf")
                max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
                if precision == "fp16" and max_abs > _FP16_MAX:
                    raise ValueError(
                        f"checkpoint tensor {raw_key!r} max abs {max_abs} overflows float16"
                    )
                if precision == "bf16" and max_abs >= _BF16_ROUND_INF_THRESHOLD:
                    raise ValueError(
                        f"checkpoint tensor {raw_key!r} max abs {max_abs} overflows bfloat16"
                    )
                loaded[canon_key] = arr

    if cfg.has_mlm_head:
        if "unembedding_projection.weight" not in loaded:
            loaded["unembedding_projection.weight"] = loaded[
                "embed_tokens.embedding_projection.weight"
            ]
        if "lm_head.weight" not in loaded:
            loaded["lm_head.weight"] = loaded["embed_tokens.word_embeddings.weight"]

    return loaded
