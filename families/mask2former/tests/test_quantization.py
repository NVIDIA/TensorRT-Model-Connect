# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mask2Former FP8 weight-only self-quantization: weight quantizer, layer list, context, engine."""

from __future__ import annotations

import dataclasses
import json

import ml_dtypes
import numpy as np
import pytest

from families.mask2former import model as model_module
from families.mask2former import quantization
from families.mask2former import weights as weights_module
from families.mask2former.config import Mask2FormerConfig
from families.mask2former.quantization import (
    layer_names,
    quantize_fp8_weight,
    quantize_mask2former,
)
from families.mask2former.swin import relative_position_index

# A miniature the graph builds: four Swin stages of 16, 8, 4 and 2 tokens per side with window 2.
TINY = Mask2FormerConfig(
    image_height=64,
    image_width=64,
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
    rescale_factor=1 / 255,
    patch_size=4,
    embed_dim=16,
    depths=(2, 2, 2, 2),
    num_heads=(1, 2, 2, 4),
    window_size=2,
    mlp_ratio=2.0,
    backbone_eps=1e-5,
    feature_size=32,
    mask_feature_size=32,
    hidden_dim=32,
    num_attention_heads=2,
    encoder_layers=2,
    encoder_feedforward_dim=64,
    decoder_layers=3,
    dim_feedforward=64,
    num_queries=4,
    labels=("a", "b", "c"),
)
# facebook/mask2former-swin-large-ade-semantic.
RELEASED = dataclasses.replace(
    TINY,
    image_height=384,
    image_width=384,
    embed_dim=192,
    depths=(2, 2, 18, 2),
    num_heads=(6, 12, 24, 48),
    window_size=12,
    mlp_ratio=4.0,
    feature_size=256,
    mask_feature_size=256,
    hidden_dim=256,
    num_attention_heads=8,
    encoder_layers=6,
    encoder_feedforward_dim=1024,
    decoder_layers=10,
    dim_feedforward=2048,
    num_queries=100,
    labels=tuple(str(index) for index in range(150)),
)


def _tiny_weights(seed: int = 0) -> dict:
    """Every tensor the graph reads, random but in the checkpoint layout."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name, (shape, dtype) in weights_module.expected_tensors(TINY).items():
        if dtype == "I64":
            weights[name] = relative_position_index(TINY.window_size).astype(np.int64)
        elif name.endswith(
            ("norm.weight", "layernorm_before.weight", "layernorm_after.weight")
        ) or (".1.weight" in name and len(shape) == 1):
            weights[name] = np.ones(shape, np.float32)
        else:
            weights[name] = (rng.standard_normal(shape) * 0.2).astype(np.float32)
    return weights


def test_quantize_fp8_weight_per_tensor_and_per_channel() -> None:
    weight = np.asarray([[1.0, -2.0], [0.5, 0.25]], dtype=np.float32)
    packed, scale = quantize_fp8_weight(weight, per_channel=False)
    assert scale.shape == (1,) and scale[0] == pytest.approx(2.0 / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[0]
    np.testing.assert_allclose(restored, weight, rtol=0.07)
    conv = np.stack([np.full((2, 3, 3), 1.0), np.full((2, 3, 3), 0.01)]).astype(np.float32)
    packed, scale = quantize_fp8_weight(conv, per_channel=True)
    np.testing.assert_allclose(scale, [1.0 / 448, 0.01 / 448], rtol=1e-6)
    assert packed.shape == conv.shape and packed.dtype == np.uint8
    assert (packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) == 448).all()


def test_quantize_fp8_weight_rejects_a_zero_tensor_or_channel() -> None:
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), np.float32), per_channel=False)
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.stack([np.ones((1, 1, 1)), np.zeros((1, 1, 1))]), per_channel=True)


def test_layer_names_cover_the_swin_linears_pixel_decoder_and_dense_convolutions() -> None:
    names = layer_names(RELEASED)
    assert len(names) == 24 * 5 + 3 + 6 * 4 + 6 == 153
    assert len(set(names)) == len(names)
    expected = set(weights_module.expected_tensors(RELEASED))
    assert all(f"{name}.weight" in expected for name in names)
    for kept in (
        "attention.output",
        "sampling_offsets",
        "attention_weights",
        "patch_embeddings",
        "transformer_module",
        "class_predictor",
    ):
        assert not any(kept in name for name in names)


def test_context_quantizes_the_loaded_weights() -> None:
    weights = _tiny_weights()
    context = quantize_mask2former(TINY, weights, "fp8", precision="fp16")
    assert set(context.weights) == set(layer_names(TINY))
    query = context.weights[
        "model.pixel_level_module.encoder.encoder.layers.0.blocks.0.attention.self.query"
    ]
    assert query.packed.shape == (16, 16) and query.weight_scale.shape == (1,)
    conv = context.weights["model.pixel_level_module.decoder.layer_1.0"]
    assert conv.packed.shape == (32, 32, 3, 3) and conv.weight_scale.shape == (32,)
    assert context.should_quantize("model.pixel_level_module.decoder.mask_projection")
    assert not context.should_quantize("model.pixel_level_module.decoder.adapter_1.1")


@pytest.mark.parametrize("change", ["missing", "quantized", "fp32", "int8"])
def test_context_refuses_bad_inputs(change) -> None:
    weights = _tiny_weights()
    precision, method = "fp16", "fp8"
    if change == "missing":
        weights.pop("model.pixel_level_module.decoder.layer_1.0.weight")
    elif change == "quantized":
        weights["model.pixel_level_module.decoder.layer_1.0.input_scale"] = np.ones(1, np.float32)
    elif change == "fp32":
        precision = "fp32"
    else:
        method = "int8"
    with pytest.raises((ValueError, NotImplementedError)):
        quantize_mask2former(TINY, weights, method, precision=precision)


@pytest.mark.trt
def test_tiny_fp8_engine_keeps_fp8_weights_and_tracks_fp16(monkeypatch) -> None:
    import tensorrt as trt
    import torch

    weights = _tiny_weights()
    context = quantize_mask2former(TINY, weights, "fp8", precision="fp16")

    def fast_build(builder_config, quant_ctx):
        # Tactic search at the family level takes minutes; level 0 keeps this test short.
        quantization.configure_fp8_build(builder_config, quant_ctx)
        builder_config.builder_optimization_level = 0

    monkeypatch.setattr(model_module, "configure_fp8_build", fast_build)
    pixels = np.random.default_rng(3).normal(0, 0.5, (1, 3, 64, 64)).astype(np.float32)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    outputs = {}
    for label, quant in (("fp16", None), ("fp8", context)):
        engine = runtime.deserialize_cuda_engine(
            model_module._build_engine(weights, TINY, precision="fp16", verbose=False, quant=quant)
        )
        if quant is not None:
            layers = json.loads(
                engine.create_engine_inspector().get_engine_information(
                    trt.LayerInformationFormat.JSON
                )
            )["Layers"]
            # TensorRT keeps the FP8 weights in the plan (the plan is smaller than fp16).
            assert any("fp8" in json.dumps(layer).lower() for layer in layers)
        execution = engine.create_execution_context()
        source = torch.from_numpy(pixels).cuda()
        scores = torch.empty((1, 3, 384, 384), device="cuda")
        execution.set_tensor_address("pixel_values", source.data_ptr())
        execution.set_tensor_address("semantic_scores", scores.data_ptr())
        assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = scores.cpu().numpy()
    assert np.isfinite(outputs["fp8"]).all()
    # Relative RMS error over the score maps: about 0.06 on this random model, and 0.3 when the
    # weight scales are 3 or 10 times too small (clipped weights).
    difference = outputs["fp8"] - outputs["fp16"]
    error = np.sqrt(np.mean(difference**2) / np.mean(outputs["fp16"] ** 2))
    assert error < 0.15
