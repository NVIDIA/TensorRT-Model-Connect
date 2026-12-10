# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Released external predictor configuration; independent of the selected backend."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DFlash2Config:
    raw: dict
    feature_layers: tuple[int, ...]
    hidden: int
    vocab: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    mask_token: int
    epsilon: float
    window: int
    group_size: int
    kernel_size: int
    selector_rank: int
    selector_top_k: int
    query_rows: int = 8

    @classmethod
    def from_dict(cls, raw, target):
        policy = raw.get("dflash_config") or {}
        # The released Flash companion is trained on post-layer stream means.
        # A next-mix export has the same feature width but consumes a different tensor.
        tap = policy.get("hc_tap_mode")
        if tap is None:
            tap = raw.get("hc_tap_mode")
        artifact = raw.get("specforge_artifact")
        if tap is None:
            tap = (
                "next_mix"
                if isinstance(artifact, dict) and artifact.get("format") == "sglang"
                else "stream_mean"
            )
        if tap != "stream_mean":
            raise ValueError("Flash-Next DFlash2 requires stream_mean target features")
        feature_layers = tuple(policy.get("target_layer_ids", ()))
        h, v, layers = (
            int(raw["hidden_size"]),
            int(raw["vocab_size"]),
            int(raw["num_hidden_layers"]),
        )
        if (
            raw.get("architectures") != ["DFlash2DraftModel"]
            or h != target["hidden_size"]
            or v != target["vocab_size"]
            or raw.get("num_target_layers") != target["num_hidden_layers"]
            or policy.get("block_size") != 8
            or feature_layers != (5, 15, 25, 35, 45)
            or len(set(feature_layers)) != len(feature_layers)
            or any(
                type(i) is not int or not 0 <= i < target["num_hidden_layers"]
                for i in feature_layers
            )
        ):
            raise ValueError("Flash-Next DFlash2 companion does not match target/block8 contract")
        if (
            raw.get("attention_bias", False)
            or raw.get("hidden_act", "silu") != "silu"
            or raw.get("is_causal", False)
            or raw.get("attention_sink_bias", False)
            or raw.get("layer_types") != ["sliding_attention"] * layers
            or raw.get("quantization_config")
        ):
            raise ValueError("Unsupported Flash-Next DFlash2 attention/projection contract")
        heads, kv = int(raw["num_attention_heads"]), int(raw["num_key_value_heads"])
        dim = int(raw.get("head_dim", h // max(heads, 1)))
        width, window = int(raw["intermediate_size"]), int(raw["sliding_window"])
        group, kernel = int(policy["conv_group_size"]), int(policy["conv_kernel_size"])
        rank, top_k = int(policy["selector_rank"]), int(policy["selector_top_k"])
        mask, eps = int(policy["mask_token_id"]), float(raw.get("rms_norm_eps", 1e-6))
        if (
            min(h, v, layers, heads, kv, dim, width, window, group, rank) <= 0
            or heads % kv
            or dim % 2
            or h % group
            or kernel != 2
            or top_k != 16
            or top_k > v
            or not 0 <= mask < v
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("Invalid Flash-Next DFlash2 geometry")
        if (h, v, layers, heads, kv, dim, width, window, group, rank, mask) != (
            2560,
            248320,
            5,
            32,
            8,
            128,
            7680,
            2048,
            16,
            256,
            248077,
        ):
            raise ValueError("Expected the documented Flash-Next DFlash2 companion")
        if raw.get("rope_parameters") != {"rope_type": "default", "rope_theta": 10000}:
            raise ValueError("Unsupported Flash-Next DFlash2 rotary parameters")
        return cls(
            raw,
            feature_layers,
            h,
            v,
            layers,
            heads,
            kv,
            dim,
            width,
            mask,
            eps,
            window,
            group,
            kernel,
            rank,
            top_k,
        )
