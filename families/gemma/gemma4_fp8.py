# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static E4M3 decoder projections in ModelOpt-prepared Gemma4 checkpoints."""

from __future__ import annotations


def matches_e2b(raw, quant, exported):
    """Admit only the default backbone recipe, not KV, tower or shared-PLE quantization."""
    text = raw.get("text_config") or raw
    fp8 = {"dynamic": False, "num_bits": 8, "type": "float"}
    excluded = {"lm_head", "model.audio_tower*", "model.embed_audio*", "model.embed_vision*",
                "model.language_model.per_layer_model_projection", "model.vision_tower*"}
    return (
        text.get("model_type") == "gemma4_text"
        and (text.get("hidden_size"), text.get("num_hidden_layers"),
             text.get("num_kv_shared_layers"), text.get("hidden_size_per_layer_input")) == (1536, 35, 20, 256)
        and quant.get("quant_method") == "modelopt" and quant.get("quant_algo") == "FP8"
        and quant.get("config_groups") == {"group_0": {
            "weights": fp8, "input_activations": fp8, "targets": ["Linear"]}}
        and exported.get("quant_algo") == "FP8" and not exported.get("kv_cache_quant_algo")
        and not quant.get("kv_cache_scheme")
        and set(quant.get("ignore") or ()) == set(exported.get("exclude_modules") or ()) == excluded
    )


def validate_backbone(raw, readers):
    """Reject missing or extra scales rather than running uncalibrated projections."""
    prefix = "model.language_model."
    names = set()
    for i in range(raw["num_hidden_layers"]):
        stems = ["mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "per_layer_input_gate",
                 "per_layer_projection", "self_attn.q_proj", "self_attn.o_proj"]
        if i < raw["num_hidden_layers"] - raw["num_kv_shared_layers"]:
            stems += ["self_attn.k_proj", "self_attn.v_proj"]
        names.update(f"{prefix}layers.{i}.{stem}" for stem in stems)
    expected = {n + suffix for n in names for suffix in (".weight_scale", ".input_scale")}
    actual = {n for n in readers.tensor_map if n.endswith((".weight_scale", ".input_scale",
                                                           ".weight_scale_2", ".k_scale", ".v_scale", ".q_scale"))}
    if actual != expected or any(n + ".weight" not in readers.tensor_map for n in names):
        raise ValueError("Gemma4 E2B FP8 requires the complete calibrated decoder projection layout")


def linear(graph, value, name):
    """Preserve the source E4M3 bits and both independent per-tensor scales."""
    import ml_dtypes
    import numpy as np
    import tensorrt as trt

    def read(suffix):
        key = f"{graph.prefix}.{name}.{suffix}"
        return graph.readers.tensor_map[key].get_tensor(key)

    def scale(suffix):
        x = np.asarray(read(suffix), dtype=np.float32).reshape(-1)
        if x.size != 1 or not np.isfinite(x[0]) or x[0] <= 0:
            raise ValueError(f"Gemma4 FP8 {name}.{suffix} must be a positive finite scalar")
        return graph.const(x)

    w = read("weight")
    if w.dtype != np.dtype(ml_dtypes.float8_e4m3fn) or w.ndim != 2 or w.shape[1] != value.shape[-1]:
        raise ValueError(f"Gemma4 FP8 {name} requires a rank-two E4M3 weight matching the input")
    packed = np.ascontiguousarray(w.view(np.uint8))
    graph.buffers.append(packed)
    weight = graph.net.add_constant(w.shape, trt.Weights(
        trt.fp8, packed.ctypes.data, packed.size)).get_output(0)
    ws, xs = scale("weight_scale"), scale("input_scale")
    weight = graph.net.add_dequantize(weight, ws, graph.dtype).get_output(0)
    # The gated MLP product can exceed FP16 range before its input scale is applied.
    x = graph.net.add_quantize(value, xs, trt.fp8).get_output(0)
    x = graph.net.add_dequantize(x, xs, value.dtype).get_output(0)
    return graph.net.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                                         graph.cast(weight, value.dtype), trt.MatrixOperation.TRANSPOSE).get_output(0)
