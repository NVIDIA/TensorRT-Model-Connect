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
        # The published SGLang companion consumes the *following* layer's
        # attention input mixer, not a mean of the residual streams.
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
        if tap != "next_mix":
            raise ValueError("Qwen4-MoE DFlash2 requires next_mix target features")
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
            or target["num_hidden_layers"] != 40
            or raw.get("num_target_layers") not in (None, 40)
            or policy.get("block_size") != 8
            or feature_layers != (19, 23, 27, 31, 35)
            or len(set(feature_layers)) != len(feature_layers)
            or any(
                type(i) is not int or not 0 <= i < target["num_hidden_layers"]
                for i in feature_layers
            )
        ):
            raise ValueError("Qwen4-MoE DFlash2 companion does not match target/block8 contract")
        if (
            raw.get("attention_bias", False)
            or raw.get("hidden_act", "silu") != "silu"
            or raw.get("is_causal") is not True
            or raw.get("attention_sink_bias", False)
            or raw.get("layer_types") != ["sliding_attention"] * layers
            or raw.get("quantization_config")
        ):
            raise ValueError("Unsupported Qwen4-MoE DFlash2 attention/projection contract")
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
            raise ValueError("Invalid Qwen4-MoE DFlash2 geometry")
        if (h, v, layers, heads, kv, dim, width, window, group, rank, mask) != (
            2048,
            248320,
            5,
            16,
            2,
            128,
            6144,
            2048,
            16,
            256,
            248077,
        ):
            raise ValueError("Expected the documented Qwen4-MoE DFlash2 companion")
        if raw.get("rope_parameters") != {"rope_type": "default", "rope_theta": 10000000, "use_fope": False, "partial_rotary_factor": 1.0}:
            raise ValueError("Unsupported Qwen4-MoE DFlash2 rotary parameters")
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


def verification_policy(request, config, input_limit):
    """The hybrid target supports up to 64 tree nodes; the predictor always has eight query rows."""
    children = getattr(request, "spec_draft_top_k", None)
    budget = getattr(request, "spec_verify_tokens", None)
    if getattr(request, "draft_dir", None) is None:
        if children is not None or budget is not None:
            raise ValueError("Qwen4-MoE DFlash2 verification options require a draft companion")
        return 1, 8
    children = 1 if children is None else children
    if type(children) is not int or not 1 <= children <= 16:
        raise ValueError("Qwen4-MoE DFlash2 draft_top_k must be an integer from 1 to 16")
    budget = (8 if children == 1 else 32) if budget is None else budget
    if (type(budget) is not int or not children < budget <= min(64, input_limit)
            or (children == 1 and budget != 8) or (children > 1 and not config.mixed_nvfp4)):
        raise ValueError("Invalid Qwen4-MoE chain or hybrid mixed-checkpoint tree verification profile")
    return children, budget
