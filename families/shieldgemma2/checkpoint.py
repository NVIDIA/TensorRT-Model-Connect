# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors header validation and BF16/FP32 weight loading for ShieldGemma 2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import ModelConfig, _unique_object, read_json_object
from .prompt import EncodedPolicy

_ALLOWED_DTYPES = frozenset({"BF16", "F32"})
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def expected_weight_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    v = config.vision
    t = config.text
    shapes: dict[str, tuple[int, ...]] = {}

    vp = "model.vision_tower.vision_model"
    shapes[f"{vp}.embeddings.patch_embedding.weight"] = (
        v.hidden_size,
        v.num_channels,
        v.patch_size,
        v.patch_size,
    )
    shapes[f"{vp}.embeddings.patch_embedding.bias"] = (v.hidden_size,)
    shapes[f"{vp}.embeddings.position_embedding.weight"] = (v.num_patches, v.hidden_size)

    for layer in range(v.num_hidden_layers):
        lp = f"{vp}.encoder.layers.{layer}"
        shapes[f"{lp}.layer_norm1.weight"] = (v.hidden_size,)
        shapes[f"{lp}.layer_norm1.bias"] = (v.hidden_size,)
        shapes[f"{lp}.layer_norm2.weight"] = (v.hidden_size,)
        shapes[f"{lp}.layer_norm2.bias"] = (v.hidden_size,)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{lp}.self_attn.{proj}.weight"] = (v.hidden_size, v.hidden_size)
            shapes[f"{lp}.self_attn.{proj}.bias"] = (v.hidden_size,)
        shapes[f"{lp}.mlp.fc1.weight"] = (v.intermediate_size, v.hidden_size)
        shapes[f"{lp}.mlp.fc1.bias"] = (v.intermediate_size,)
        shapes[f"{lp}.mlp.fc2.weight"] = (v.hidden_size, v.intermediate_size)
        shapes[f"{lp}.mlp.fc2.bias"] = (v.hidden_size,)

    shapes[f"{vp}.post_layernorm.weight"] = (v.hidden_size,)
    shapes[f"{vp}.post_layernorm.bias"] = (v.hidden_size,)

    shapes["model.multi_modal_projector.mm_soft_emb_norm.weight"] = (v.hidden_size,)
    shapes["model.multi_modal_projector.mm_input_projection_weight"] = (v.hidden_size, t.hidden_size)

    tp = "model.language_model.model"
    shapes[f"{tp}.embed_tokens.weight"] = (t.vocab_size, t.hidden_size)
    q_width = t.num_attention_heads * t.head_dim
    kv_width = t.num_key_value_heads * t.head_dim
    for layer in range(t.num_hidden_layers):
        lp = f"{tp}.layers.{layer}"
        shapes[f"{lp}.input_layernorm.weight"] = (t.hidden_size,)
        shapes[f"{lp}.post_attention_layernorm.weight"] = (t.hidden_size,)
        shapes[f"{lp}.pre_feedforward_layernorm.weight"] = (t.hidden_size,)
        shapes[f"{lp}.post_feedforward_layernorm.weight"] = (t.hidden_size,)
        shapes[f"{lp}.self_attn.q_proj.weight"] = (q_width, t.hidden_size)
        shapes[f"{lp}.self_attn.k_proj.weight"] = (kv_width, t.hidden_size)
        shapes[f"{lp}.self_attn.v_proj.weight"] = (kv_width, t.hidden_size)
        shapes[f"{lp}.self_attn.o_proj.weight"] = (t.hidden_size, q_width)
        shapes[f"{lp}.self_attn.q_norm.weight"] = (t.head_dim,)
        shapes[f"{lp}.self_attn.k_norm.weight"] = (t.head_dim,)
        shapes[f"{lp}.mlp.gate_proj.weight"] = (t.intermediate_size, t.hidden_size)
        shapes[f"{lp}.mlp.up_proj.weight"] = (t.intermediate_size, t.hidden_size)
        shapes[f"{lp}.mlp.down_proj.weight"] = (t.hidden_size, t.intermediate_size)
    shapes[f"{tp}.norm.weight"] = (t.hidden_size,)
    return shapes


def f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to IEEE round-to-nearest-even BF16 stored as uint16."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Decode BF16 stored as uint16 into float32."""
    u32 = np.ascontiguousarray(raw_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, object]]]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated safetensors header in {path.name}")
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        header_len = int.from_bytes(length_bytes, "little", signed=False)
        if header_len > _MAX_SAFETENSORS_HEADER_BYTES or header_len > file_size - 8:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path.name}")
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path.name}")
    parsed = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header in {path.name}")
    return 8 + header_len, parsed


def _resolve_shard_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        index = read_json_object(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid ShieldGemma 2 model.safetensors.index.json weight_map")
        seen_shards: set[str] = set()
        for key, rel in weight_map.items():
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(rel, str)
                or not rel
                or "/" in rel
                or "\\" in rel
                or rel in {".", ".."}
                or Path(rel).name != rel
            ):
                raise ValueError(f"Invalid shard path in weight_map: {rel!r}")
            seen_shards.add(rel)
        shards: list[Path] = []
        for rel in sorted(seen_shards):
            candidate = model_dir / rel
            if not candidate.is_file():
                raise ValueError(f"Missing or invalid safetensors shard: {rel!r}")
            shards.append(candidate)
        return shards
    if single_path.is_file():
        return [single_path]
    raise ValueError("ShieldGemma 2 checkpoint must contain model.safetensors or model.safetensors.index.json")


class CheckpointWeights:
    """Validated safetensors reader supporting BF16 and F32 without requiring torch."""

    def __init__(self, model_dir: Path, config: ModelConfig) -> None:
        self._expected = expected_weight_shapes(config)
        self._locations: dict[str, tuple[Path, int, tuple[int, ...], str, int, int]] = {}
        shards = _resolve_shard_files(model_dir)
        for shard in shards:
            data_base, header = _read_safetensors_header(shard)
            file_size = shard.stat().st_size
            payload_size = file_size - data_base
            shard_ranges: list[tuple[int, int, str]] = []
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if name in self._locations:
                    raise ValueError(f"Duplicate checkpoint tensor across shards: {name}")
                if not isinstance(meta, dict):
                    raise ValueError(f"Invalid safetensors tensor metadata: {name}")
                dtype = meta.get("dtype")
                shape_raw = meta.get("shape")
                offsets = meta.get("data_offsets")
                if (
                    not isinstance(dtype, str)
                    or not isinstance(shape_raw, list)
                    or not isinstance(offsets, list)
                    or len(offsets) != 2
                    or type(offsets[0]) is not int
                    or type(offsets[1]) is not int
                ):
                    raise ValueError(f"Malformed safetensors entry for {name}")
                start, end = offsets
                if start < 0 or end < start or data_base + end > file_size:
                    raise ValueError(f"Out-of-bounds safetensors offsets for {name}")
                if any(type(dim) is not int or dim < 0 for dim in shape_raw):
                    raise ValueError(f"Malformed safetensors shape dimensions for {name}: {shape_raw!r}")
                shape = tuple(shape_raw)
                shard_ranges.append((start, end, name))
                self._locations[name] = (shard, data_base, shape, dtype, start, end)

            shard_ranges.sort(key=lambda item: (item[0], item[1]))
            cursor = 0
            for start, end, name in shard_ranges:
                if start < cursor:
                    raise ValueError(f"Overlapping safetensors data range in {shard.name} at {name}")
                if start > cursor:
                    raise ValueError(f"Gap in safetensors data layout in {shard.name} before {name}")
                cursor = end
            if cursor != payload_size:
                raise ValueError(
                    f"Safetensors payload boundary mismatch in {shard.name}: ended at {cursor}, expected {payload_size}"
                )

        actual_keys = set(self._locations)
        expected_keys = set(self._expected)
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing or extra:
            raise ValueError(
                f"ShieldGemma 2 checkpoint tensors do not match config "
                f"(missing={missing[:5]}, extra={extra[:5]})"
            )

        for name, expected_shape in self._expected.items():
            _, _, shape, dtype, start, end = self._locations[name]
            if shape != expected_shape:
                raise ValueError(
                    f"ShieldGemma 2 tensor {name} shape {shape} does not match expected {expected_shape}"
                )
            if dtype not in _ALLOWED_DTYPES:
                raise ValueError(f"Unsupported ShieldGemma 2 tensor dtype for {name}: {dtype}")
            elem_bytes = 2 if dtype == "BF16" else 4
            expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * elem_bytes
            if end - start != expected_bytes:
                raise ValueError(f"ShieldGemma 2 tensor {name} byte size mismatch")

    def get_f32(self, name: str) -> np.ndarray:
        shard, data_base, shape, dtype, start, end = self._locations[name]
        if dtype == "F32":
            with safe_open(shard, framework="numpy") as reader:
                arr = np.ascontiguousarray(reader.get_tensor(name), dtype=np.float32)
        else:
            with shard.open("rb") as handle:
                handle.seek(data_base + start)
                raw = handle.read(end - start)
            arr = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
        if not np.isfinite(arr).all():
            raise ValueError(f"ShieldGemma 2 tensor contains nonfinite values: {name}")
        return arr

    def get_bf16_u16(self, name: str) -> np.ndarray:
        shard, data_base, shape, dtype, start, end = self._locations[name]
        if dtype == "BF16":
            with shard.open("rb") as handle:
                handle.seek(data_base + start)
                raw = handle.read(end - start)
            arr = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
            if not np.isfinite(bf16_u16_to_f32(arr)).all():
                raise ValueError(f"ShieldGemma 2 tensor contains nonfinite values: {name}")
            return arr
        arr = f32_to_bf16_u16(self.get_f32(name))
        if not np.isfinite(bf16_u16_to_f32(arr)).all():
            raise ValueError(f"ShieldGemma 2 tensor overflows BF16: {name}")
        return arr

    def get_rows_f32(self, name: str, row_indices: list[int] | tuple[int, ...]) -> np.ndarray:
        shard, data_base, shape, dtype, start, _ = self._locations[name]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D embedding matrix for {name}, got {shape}")
        rows, cols = shape
        elem_bytes = 2 if dtype == "BF16" else 4
        row_bytes = cols * elem_bytes
        out = np.empty((len(row_indices), cols), dtype=np.float32)
        with shard.open("rb") as handle:
            for out_idx, row_idx in enumerate(row_indices):
                if not 0 <= row_idx < rows:
                    raise ValueError(f"Row index {row_idx} out of bounds for {name} ({rows} rows)")
                handle.seek(data_base + start + row_idx * row_bytes)
                raw = handle.read(row_bytes)
                if dtype == "F32":
                    row = np.frombuffer(raw, dtype=np.float32)
                else:
                    row = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16))
                if not np.isfinite(row).all():
                    raise ValueError(f"Nonfinite embedding row {row_idx} in {name}")
                out[out_idx] = row
        return out


def extract_policy_embeddings_f32(
    weights: CheckpointWeights,
    config: ModelConfig,
    policies: tuple[EncodedPolicy, ...],
    precision: str,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Extract pre-scaled non-image text token embeddings for all policies.

    Gemma3TextScaledWordEmbedding multiplies token embeddings by
    ``embed_scale.to(weight.dtype)``: in BF16 mode ``sqrt(hidden_size)`` is
    rounded to BF16 and the product is rounded to BF16, matching Transformers.
    """
    embed_key = "model.language_model.model.embed_tokens.weight"
    scale_f32 = np.float32(math.sqrt(config.text.hidden_size))
    if precision == "bf16":
        scale_val = bf16_u16_to_f32(f32_to_bf16_u16(np.asarray([scale_f32], dtype=np.float32)))[0]
    else:
        scale_val = scale_f32

    chunks: list[np.ndarray] = []
    descriptors: list[dict[str, object]] = []
    row_offset = 0
    for policy in policies:
        text_ids = policy.text_token_ids
        rows = weights.get_rows_f32(embed_key, text_ids)
        if precision == "bf16":
            # Transformers casts embed_tokens.weight to BF16 before multiplying by BF16 embed_scale.
            rows = bf16_u16_to_f32(f32_to_bf16_u16(rows))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled = rows * scale_val
            if precision == "bf16":
                scaled = bf16_u16_to_f32(f32_to_bf16_u16(scaled))
        if not np.isfinite(scaled).all():
            raise ValueError(
                f"ShieldGemma 2 policy {policy.name!r} produced nonfinite scaled embeddings"
            )
        chunks.append(np.ascontiguousarray(scaled, dtype=np.float32))
        descriptors.append(
            {
                "name": policy.name,
                "seq_len": policy.seq_len,
                "image_start": policy.image_start,
                "image_count": policy.image_count,
                "embedding_offset": row_offset,
                "text_token_count": len(text_ids),
            }
        )
        row_offset += len(text_ids)

    packed = np.concatenate(chunks, axis=0) if chunks else np.empty((0, config.text.hidden_size), dtype=np.float32)
    return np.ascontiguousarray(packed, dtype=np.float32), descriptors


def extract_binary_head_f32(weights: CheckpointWeights, config: ModelConfig) -> np.ndarray:
    """Return [2, hidden_size] FP32 weights for [yes_token_index, no_token_index]."""
    embed_key = "model.language_model.model.embed_tokens.weight"
    return weights.get_rows_f32(embed_key, [config.yes_token_index, config.no_token_index])
