# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Gemma4 Unified decoder layouts shared by the family's two builders."""


def validate_backbone(text, quant, exported, tensor_names):
    """Match the released 12B FP8 and NVFP4 recipes without dropping any calibrated scales."""
    layers = text.get("layer_types") or ()
    if (text.get("model_type") != "gemma4_unified_text"
            or (text.get("hidden_size"), text.get("num_hidden_layers")) != (3840, 48)
            or text.get("enable_moe_block") is not False or not text.get("attention_k_eq_v")
            or text.get("num_kv_shared_layers") != 0 or text.get("hidden_size_per_layer_input") != 0
            or len(layers) != 48 or layers.count("full_attention") != 8
            or layers.count("sliding_attention") != 40):
        raise ValueError("Gemma4 Unified calibration requires the documented dense 12B decoder")

    prefix = "model.language_model.layers"
    excluded = {"lm_head", "model.embed_audio*", "model.embed_vision*"}
    kind = quant.get("quant_algo")
    if kind == "NVFP4":
        layout = {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16}
        excluded.update(f"{prefix}.{i}.mlp.down_proj" for i in range(len(layers)))
        group_size = 16
    elif kind == "FP8":
        layout = {"dynamic": False, "num_bits": 8, "type": "float"}
        group_size = None
    else:
        raise ValueError("Gemma4 Unified requires a prepared FP8 or NVFP4 backbone")
    if (quant.get("quant_method") != "modelopt"
            or quant.get("config_groups") != {"group_0": {
                "weights": layout, "input_activations": layout, "targets": ["Linear"]}}
            or exported.get("quant_algo") != kind or exported.get("group_size") != group_size
            or quant.get("kv_cache_scheme") or exported.get("kv_cache_quant_algo")
            or set(quant.get("ignore") or ()) != excluded
            or set(exported.get("exclude_modules") or ()) != excluded):
        raise ValueError(f"Gemma4 Unified {kind} requires the default backbone recipe without KV or media quantization")

    projections = set()
    for i, attention in enumerate(layers):
        names = ["mlp.gate_proj", "mlp.up_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj"]
        if kind == "FP8":
            names.append("mlp.down_proj")
        if attention == "sliding_attention":  # Full attention uses K as V.
            names.append("self_attn.v_proj")
        projections.update(f"{prefix}.{i}.{name}" for name in names)
    scales = (".weight_scale", ".input_scale")
    if kind == "NVFP4":
        scales += (".weight_scale_2",)
    expected = {n + suffix for n in projections for suffix in scales}
    actual = {n for n in tensor_names if n.endswith((".weight_scale", ".input_scale", ".weight_scale_2",
                                                     ".k_scale", ".v_scale", ".q_scale"))}
    if expected != actual or any(n + ".weight" not in tensor_names for n in projections):
        raise ValueError(f"Gemma4 Unified {kind} checkpoint does not contain the expected decoder projections")
