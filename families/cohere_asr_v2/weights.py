# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors weight loading, shape validation, and eval BatchNorm folding for Cohere ASR v2."""

from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path

import ml_dtypes
import numpy as np

from .config import ModelSpec, read_json

_BATCHNORM_EPS = 1e-5
_ALLOWED_DTYPES = frozenset({"BF16", "F32"})


def _expected_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    enc = spec.encoder
    dec = spec.decoder
    num_sub_layers = int(round(math.log2(enc.subsampling_factor)))
    k_sub = enc.subsampling_conv_kernel_size
    c_sub = enc.subsampling_conv_channels
    out_mel = enc.num_mel_bins // enc.subsampling_factor

    shapes: dict[str, tuple[int, ...]] = {
        "encoder.pre_encode.conv.0.weight": (c_sub, 1, k_sub, k_sub),
        "encoder.pre_encode.conv.0.bias": (c_sub,),
        "encoder.pre_encode.out.weight": (enc.hidden_size, c_sub * out_mel),
        "encoder.pre_encode.out.bias": (enc.hidden_size,),
        "encoder.final_norm.weight": (enc.hidden_size,),
    }

    conv_idx = 2
    for _ in range(num_sub_layers - 1):
        shapes[f"encoder.pre_encode.conv.{conv_idx}.weight"] = (c_sub, 1, k_sub, k_sub)
        shapes[f"encoder.pre_encode.conv.{conv_idx}.bias"] = (c_sub,)
        shapes[f"encoder.pre_encode.conv.{conv_idx + 1}.weight"] = (c_sub, c_sub, 1, 1)
        shapes[f"encoder.pre_encode.conv.{conv_idx + 1}.bias"] = (c_sub,)
        conv_idx += 3

    for i in range(enc.num_hidden_layers):
        p = f"encoder.layers.{i}"
        for ff in ("feed_forward1", "feed_forward2"):
            shapes[f"{p}.norm_{ff}.weight"] = (enc.hidden_size,)
            shapes[f"{p}.{ff}.gate_proj.weight"] = (enc.intermediate_size, enc.hidden_size)
            shapes[f"{p}.{ff}.up_proj.weight"] = (enc.intermediate_size, enc.hidden_size)
            shapes[f"{p}.{ff}.down_proj.weight"] = (enc.hidden_size, enc.intermediate_size)
            if enc.mlp_bias:
                shapes[f"{p}.{ff}.gate_proj.bias"] = (enc.intermediate_size,)
                shapes[f"{p}.{ff}.up_proj.bias"] = (enc.intermediate_size,)
                shapes[f"{p}.{ff}.down_proj.bias"] = (enc.hidden_size,)

        shapes[f"{p}.norm_self_att.weight"] = (enc.hidden_size,)
        shapes[f"{p}.self_attn.linear_q.weight"] = (
            enc.num_attention_heads * enc.head_dim,
            enc.hidden_size,
        )
        shapes[f"{p}.self_attn.linear_k.weight"] = (
            enc.num_key_value_heads * enc.head_dim,
            enc.hidden_size,
        )
        shapes[f"{p}.self_attn.linear_v.weight"] = (
            enc.num_key_value_heads * enc.head_dim,
            enc.hidden_size,
        )
        shapes[f"{p}.self_attn.linear_out.weight"] = (
            enc.hidden_size,
            enc.num_attention_heads * enc.head_dim,
        )
        shapes[f"{p}.self_attn.linear_out.bias"] = (enc.hidden_size,)
        shapes[f"{p}.self_attn.q_norm.weight"] = (enc.head_dim,)
        shapes[f"{p}.self_attn.k_norm.weight"] = (enc.head_dim,)

        shapes[f"{p}.norm_conv.weight"] = (enc.hidden_size,)
        shapes[f"{p}.conv.pointwise_conv1.weight"] = (2 * enc.hidden_size, enc.hidden_size, 1)
        shapes[f"{p}.conv.pointwise_conv1.bias"] = (2 * enc.hidden_size,)
        shapes[f"{p}.conv.depthwise_conv.weight"] = (enc.hidden_size, 1, enc.conv_kernel_size)
        shapes[f"{p}.conv.depthwise_conv.bias"] = (enc.hidden_size,)
        shapes[f"{p}.conv.batch_norm.weight"] = (enc.hidden_size,)
        shapes[f"{p}.conv.batch_norm.bias"] = (enc.hidden_size,)
        shapes[f"{p}.conv.batch_norm.running_mean"] = (enc.hidden_size,)
        shapes[f"{p}.conv.batch_norm.running_var"] = (enc.hidden_size,)
        shapes[f"{p}.conv.pointwise_conv2.weight"] = (enc.hidden_size, enc.hidden_size, 1)
        shapes[f"{p}.conv.pointwise_conv2.bias"] = (enc.hidden_size,)

    dp = "transf_decoder._decoder"
    shapes[f"{dp}.encoder_bridge.weight"] = (dec.hidden_size, enc.hidden_size)
    shapes[f"{dp}.embedding.token_embedding.weight"] = (dec.vocab_size, dec.hidden_size)
    shapes[f"{dp}.final_norm.weight"] = (dec.hidden_size,)

    for i in range(dec.num_hidden_layers):
        lp = f"{dp}.layers.{i}"
        shapes[f"{lp}.self_norm.weight"] = (dec.hidden_size,)
        shapes[f"{lp}.self_attention.q_proj.weight"] = (
            dec.num_attention_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.self_attention.k_proj.weight"] = (
            dec.num_key_value_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.self_attention.v_proj.weight"] = (
            dec.num_key_value_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.self_attention.o_proj.weight"] = (
            dec.hidden_size,
            dec.num_attention_heads * dec.head_dim,
        )
        shapes[f"{lp}.self_attention.q_norm.weight"] = (dec.head_dim,)
        shapes[f"{lp}.self_attention.k_norm.weight"] = (dec.head_dim,)

        shapes[f"{lp}.cross_norm.weight"] = (dec.hidden_size,)
        shapes[f"{lp}.cross_attention.q_proj.weight"] = (
            dec.num_attention_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.cross_attention.k_proj.weight"] = (
            dec.num_attention_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.cross_attention.v_proj.weight"] = (
            dec.num_attention_heads * dec.head_dim,
            dec.hidden_size,
        )
        shapes[f"{lp}.cross_attention.o_proj.weight"] = (
            dec.hidden_size,
            dec.num_attention_heads * dec.head_dim,
        )
        shapes[f"{lp}.cross_attention.q_norm.weight"] = (dec.head_dim,)
        shapes[f"{lp}.cross_attention.k_norm.weight"] = (dec.head_dim,)

        shapes[f"{lp}.ffn_norm.weight"] = (dec.hidden_size,)
        shapes[f"{lp}.ffn.gate_proj.weight"] = (dec.intermediate_size, dec.hidden_size)
        shapes[f"{lp}.ffn.up_proj.weight"] = (dec.intermediate_size, dec.hidden_size)
        shapes[f"{lp}.ffn.down_proj.weight"] = (dec.hidden_size, dec.intermediate_size)

    return shapes


def fold_batchnorm1d(
    weight: np.ndarray,
    bias: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = _BATCHNORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm1d into exact FP32 (scale, shift) affine parameters."""
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    mean = np.asarray(running_mean, dtype=np.float64)
    var = np.asarray(running_var, dtype=np.float64)
    if np.any(var < 0.0):
        raise ValueError("cohere_asr_v2: BatchNorm1d running_var contains negative values")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scale_f64 = w / np.sqrt(var + eps)
        shift_f64 = b - mean * scale_f64
        scale = scale_f64.astype(np.float32)
        shift = shift_f64.astype(np.float32)
    if not (np.isfinite(scale).all() and np.isfinite(shift).all()):
        raise ValueError("cohere_asr_v2: folded BatchNorm1d parameters are non-finite in FP32")
    return scale, shift


def _resolve_shard_files(model_dir: Path, required_keys: set[str]) -> dict[Path, list[str]]:
    single = model_dir / "model.safetensors"
    index = model_dir / "model.safetensors.index.json"
    if single.is_file():
        return {single: sorted(required_keys)}
    if index.is_file():
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("cohere_asr_v2: model.safetensors.index.json missing weight_map")
        by_shard: dict[Path, list[str]] = {}
        for key in sorted(required_keys):
            shard_name = weight_map.get(key)
            if (
                not isinstance(shard_name, str)
                or "/" in shard_name
                or "\\" in shard_name
                or ".." in shard_name
            ):
                raise ValueError(f"cohere_asr_v2: missing or unsafe shard entry for {key}")
            shard_path = model_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"cohere_asr_v2: missing safetensors shard {shard_name}")
            by_shard.setdefault(shard_path, []).append(key)
        return by_shard
    raise FileNotFoundError(
        "cohere_asr_v2: checkpoint has neither model.safetensors nor model.safetensors.index.json"
    )


def checkpoint_tensor_names(model_dir: Path) -> set[str]:
    """Names of every tensor in the checkpoint (single file or sharded), from the headers only."""
    from safetensors import safe_open

    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="numpy") as source:
            return set(source.keys())
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("cohere_asr_v2: model.safetensors.index.json missing weight_map")
        return set(weight_map)
    raise FileNotFoundError(
        "cohere_asr_v2: checkpoint has neither model.safetensors nor model.safetensors.index.json"
    )


def load_weights(
    model_dir: Path, spec: ModelSpec, *, precision: str = "bf16"
) -> dict[str, np.ndarray]:
    """Load and validate all transcription-path tensors from safetensors.

    BF16 tensors are retained as ``ml_dtypes.bfloat16`` arrays without rounding; FP32 tensors stay
    ``np.float32``. Every tensor is checked for expected shape, allowed dtype, and finiteness.
    """
    from safetensors import safe_open

    if precision not in ("bf16", "fp32"):
        raise ValueError(f"cohere_asr_v2: unsupported weight precision {precision!r}")

    expected = _expected_shapes(spec)
    by_shard = _resolve_shard_files(model_dir, set(expected))
    shard_dtypes: dict[str, str] = {}
    weights: dict[str, np.ndarray] = {}

    with ExitStack() as stack:
        opened: list[tuple[object, list[str]]] = []
        # Validate every shard header while holding handles open before materializing any payload.
        for shard_path, keys in by_shard.items():
            source = stack.enter_context(safe_open(str(shard_path), framework="numpy"))
            available = set(source.keys())
            missing = [k for k in keys if k not in available]
            if missing:
                raise ValueError(
                    f"cohere_asr_v2: missing required tensor(s) in {shard_path.name}: {missing[:5]}"
                )
            for key in keys:
                sl = source.get_slice(key)
                shape = tuple(sl.get_shape())
                dtype = sl.get_dtype()
                if shape != expected[key]:
                    raise ValueError(
                        f"cohere_asr_v2: tensor {key} has shape {shape}, expected {expected[key]}"
                    )
                if dtype not in _ALLOWED_DTYPES:
                    raise ValueError(
                        f"cohere_asr_v2: tensor {key} has unsupported dtype {dtype}; expected BF16 or F32"
                    )
                shard_dtypes[key] = dtype
            opened.append((source, keys))

        for source, keys in opened:
            for key in keys:
                dtype = shard_dtypes[key]
                array = np.ascontiguousarray(source.get_tensor(key))
                if dtype == "BF16" and array.dtype != ml_dtypes.bfloat16:
                    array = array.view(ml_dtypes.bfloat16)
                flat = array.ravel()
                check_bf16 = (
                    precision == "bf16" and dtype == "F32" and ".conv.batch_norm." not in key
                )
                chunk_elems = 1 << 20
                for start in range(0, flat.size, chunk_elems):
                    chunk_f32 = flat[start : start + chunk_elems].astype(np.float32)
                    if not np.isfinite(chunk_f32).all():
                        raise ValueError(f"cohere_asr_v2: tensor {key} contains non-finite values")
                    if check_bf16:
                        with np.errstate(over="ignore", invalid="ignore"):
                            bf16_f32 = chunk_f32.astype(ml_dtypes.bfloat16).astype(np.float32)
                        if not np.isfinite(bf16_f32).all():
                            raise ValueError(
                                f"cohere_asr_v2: tensor {key} overflows bfloat16 conversion"
                            )
                weights[key] = array

    return weights
