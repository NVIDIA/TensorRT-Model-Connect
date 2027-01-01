# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import ml_dtypes
import numpy as np
import pytest

from families.kolors.model import build_engine, split_attention
from families.kolors.quantization import (
    FP8_E4M3_MAX,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate,
    calibration_token_ids,
    encoder_quantization,
    quantize_fp8_weight,
)
from families.kolors.tests.test_model import run_engine, tiny_encoder

TOKENS = [[64790, 64792, 3, 17, 99, 127, 64, 5], [64790, 64792, 21, 34, 55, 89, 0, 1, 2, 3, 4, 5]]


def test_fp8_weight_bytes_and_scale():
    weight = np.array([[0.5, -1.0, 2.0], [0.0, 0.25, -4.0]], dtype=np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == 4.0 / FP8_E4M3_MAX and packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=2**-3)
    assert quantize_fp8_weight(np.zeros((2, 2)))[1] == WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(np.array([[np.inf]]))


def test_calibration_prompts_are_chatglm_token_ids():
    batches = calibration_token_ids()
    assert len(batches) == 48
    assert all(ids[:2] == [64790, 64792] and 3 <= len(ids) <= 64 for ids in batches)
    assert all(0 <= token < 65024 for ids in batches for token in ids)


def _diffusers_encoder(weights, cfg):
    import torch
    from diffusers.pipelines.kolors.text_encoder import ChatGLMConfig, ChatGLMModel

    config = ChatGLMConfig(
        num_layers=cfg["num_layers"],
        padded_vocab_size=128,
        hidden_size=cfg["hidden_size"],
        ffn_hidden_size=cfg["ffn_hidden_size"],
        kv_channels=cfg["head_dim"],
        num_attention_heads=cfg["num_attention_heads"],
        seq_length=64,
        layernorm_epsilon=cfg["layernorm_epsilon"],
        rmsnorm=True,
        apply_residual_connection_post_layernorm=False,
        post_layer_norm=True,
        add_bias_linear=False,
        add_qkv_bias=True,
        multi_query_attention=True,
        multi_query_group_num=cfg["num_key_value_heads"],
        original_rope=True,
        apply_query_key_layer_scaling=True,
        attention_softmax_in_fp32=True,
        fp32_residual_connection=False,
    )
    model = ChatGLMModel(config, empty_init=True)
    state = {name: torch.from_numpy(value) for name, value in weights.items()}
    for layer in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{layer}.self_attention."
        for suffix in ("weight", "bias"):
            state[prefix + "query_key_value." + suffix] = torch.cat(
                [state.pop(prefix + f"{name}_proj.{suffix}") for name in ("q", "k", "v")]
            )
        state[prefix + "dense.weight"] = state.pop(prefix + "o_proj.weight")
    state["output_layer.weight"] = torch.zeros(128, cfg["hidden_size"])
    model.load_state_dict(state, strict=False)
    return model.eval()


def test_calibration_matches_diffusers_chatglm():
    import torch

    weights, cfg = tiny_encoder()
    model = _diffusers_encoder(weights, cfg)
    seen = {}
    hooks = []
    for layer, block in enumerate(model.encoder.layers):
        for name in PROJECTIONS:
            module = block.get_submodule(name)
            key = f"encoder.layers.{layer}.{name}"

            def record(_, inputs, key=key):
                seen[key] = max(seen.get(key, 0.0), float(inputs[0].abs().max()))

            hooks.append(module.register_forward_pre_hook(record))
    tokens = [[token % 128 for token in ids] for ids in TOKENS]
    with torch.inference_mode():
        for ids in tokens:
            inputs = torch.tensor([ids])
            model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False)
    amax = calibrate(weights, cfg, tokens, device="cpu")
    assert sorted(amax) == sorted(seen)
    for key, value in seen.items():
        assert amax[key] == pytest.approx(value, rel=1e-4), key


def test_split_attention_and_scales_cover_every_projection():
    weights, cfg = tiny_encoder()
    fused = {}
    for layer in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{layer}.self_attention."
        for suffix in ("weight", "bias"):
            fused[prefix + "query_key_value." + suffix] = np.concatenate(
                [weights[prefix + f"{name}_proj.{suffix}"] for name in ("q", "k", "v")]
            )
        fused[prefix + "dense.weight"] = weights[prefix + "o_proj.weight"]
    split_attention(fused, cfg)
    for name, value in fused.items():
        np.testing.assert_array_equal(value, weights[name])
    quant = encoder_quantization(
        weights, cfg, "fp8", [[token % 128 for token in ids] for ids in TOKENS]
    )
    projections = [name for name in weights if name.endswith("_proj.weight") or ".mlp." in name]
    assert sorted(quant.input_scales) == sorted(name[: -len(".weight")] for name in projections)
    for layer in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{layer}.self_attention."
        assert len({quant.input_scales[prefix + f"{name}_proj"] for name in "qkv"}) == 1
    with pytest.raises(ValueError, match="fp8"):
        encoder_quantization(weights, cfg, "nvfp4", TOKENS)
    with pytest.raises(ValueError, match="non-empty"):
        calibrate(weights, cfg, [[]])


@pytest.mark.gpu
def test_fp8_encoder_runs_fp8_gemms_close_to_fp16():
    import tensorrt as trt

    weights, cfg = tiny_encoder()
    tokens = [[token % 128 for token in ids] for ids in TOKENS]
    quant = encoder_quantization(weights, cfg, "fp8", tokens)
    plan = build_engine(weights, cfg, precision="fp16", quant=quant)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert '"FP8"' in layers or "Float8" in layers or "fp8" in layers.lower()
    reference = run_engine(build_engine(weights, cfg, precision="fp32"), tokens[1])
    actual = run_engine(plan, tokens[1])
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < 0.1
