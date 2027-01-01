# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 recipe, build-time calibration rules and request validation (CPU only)."""

import json

import numpy as np
import pytest

from families.seamless_m4t import quantization
from families.seamless_m4t.model import build
from families.seamless_m4t.quantization import (
    FP8_E4M3_MAX,
    calibration_samples,
    fp8_quantization,
    projection_names,
    quantize_fp8_weight,
    reject_quantized_checkpoint,
)
from tensorrt_model_connect import BuildRequest

CONFIG = dict(encoder_layers=12, decoder_layers=12)


def test_recipe_covers_every_encoder_and_decoder_projection():
    names = projection_names(CONFIG)
    assert len(names) == len(set(names)) == 12 * 6 + 12 * 10
    assert "text_encoder.layers.0.self_attn.out_proj" in names
    assert "text_decoder.layers.11.cross_attention.v_proj" in names
    assert "text_decoder.layers.11.ffn.fc2" in names
    assert not any("cross_attention" in name for name in names if name.startswith("text_encoder"))
    assert not any(name.startswith(("lm_head", "shared")) for name in names)


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import torch

    rng = np.random.default_rng(3)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    _, shared = quantize_fp8_weight(weight, 2 * float(np.abs(weight).max()))
    assert shared == pytest.approx(2 * scale)
    with pytest.raises(ValueError, match="finite positive amax"):
        quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_calibration_samples_are_valid_and_differ_from_the_e2e_prompts():
    from pathlib import Path

    samples, max_new_tokens = calibration_samples()
    assert len(samples) >= 32 and 16 <= max_new_tokens <= 128
    assert len({sample["text"] for sample in samples}) == len(samples)
    assert all(set(sample) == {"source", "target", "text"} for sample in samples)
    assert all(len(sample["source"]) == len(sample["target"]) == 3 for sample in samples)
    prompts = set()
    for path in (Path(__file__).parent / "manifests").glob("*.json"):
        for case in json.loads(path.read_text())["testcases"]:
            prompts.update(request["prompt"] for request in case["requests"])
    assert prompts and not prompts.intersection(sample["text"] for sample in samples)


def _fake_amax(monkeypatch, values):
    calls = []

    def calibrate(root, names):
        calls.append(root)
        return {name: values(name) for name in names}

    monkeypatch.setattr(quantization, "calibrate_input_amax", calibrate)
    return calls


def _weights():
    rng = np.random.default_rng(5)
    return {
        name + ".weight": rng.standard_normal((4, 4)).astype(np.float32)
        for name in projection_names(CONFIG)
    }


def test_scales_are_calibrated_amax_over_448_and_qkv_share_one_weight_scale(monkeypatch):
    calls = _fake_amax(monkeypatch, lambda name: 8.96)
    weights = _weights()
    context = fp8_quantization("checkpoint", CONFIG, weights, "fp8")
    assert calls == ["checkpoint"]
    assert set(context.input_scales) == set(projection_names(CONFIG))
    assert all(scale == pytest.approx(0.02) for scale in context.input_scales.values())
    block = "text_decoder.layers.3."
    group = [block + f"self_attn.{key}_proj" for key in "qkv"]
    expected = max(float(np.abs(weights[name + ".weight"]).max()) for name in group)
    assert [context.weight_amax[name] for name in group] == [expected] * 3
    cross = [block + f"cross_attention.{key}_proj" for key in "kv"]
    assert context.weight_amax[cross[0]] == context.weight_amax[cross[1]]
    assert block + "cross_attention.q_proj" not in context.weight_amax
    assert block + "ffn.fc1" not in context.weight_amax


def test_outlier_rule_keeps_only_inputs_above_20x_the_median_of_their_kind(monkeypatch):
    outlier = "text_encoder.layers.4.ffn.fc2"
    near = "text_encoder.layers.5.ffn.fc2"
    _fake_amax(monkeypatch, lambda name: {outlier: 2.1e3, near: 1.9e3}.get(name, 100.0))
    context = fp8_quantization("checkpoint", CONFIG, _weights(), "fp8")
    assert outlier not in context.input_scales and not context.covers(outlier)
    assert context.input_scales[near] == pytest.approx(1.9e3 / FP8_E4M3_MAX)
    assert len(context.input_scales) == len(projection_names(CONFIG)) - 1


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_a_projection_without_a_finite_positive_range_is_rejected(monkeypatch, value):
    broken = "text_decoder.layers.0.self_attn.q_proj"
    _fake_amax(monkeypatch, lambda name: value if name == broken else 1.0)
    with pytest.raises(ValueError, match=broken):
        fp8_quantization("checkpoint", CONFIG, _weights(), "fp8")


def test_only_fp8_is_a_quantization_format(monkeypatch):
    _fake_amax(monkeypatch, lambda name: 1.0)
    with pytest.raises(ValueError, match="none or fp8"):
        fp8_quantization("checkpoint", CONFIG, _weights(), "nvfp4")


def test_an_already_quantized_checkpoint_is_rejected():
    reject_quantized_checkpoint({}, ["text_encoder.layers.0.ffn.fc1.weight"])
    with pytest.raises(ValueError, match="already quantized"):
        reject_quantized_checkpoint({"quantization_config": {"quant_method": "fp8"}}, [])
    for suffix in ("input_scale", "weight_scale", "weight_scale_2"):
        with pytest.raises(ValueError, match="already quantized"):
            reject_quantized_checkpoint({}, [f"text_decoder.layers.0.ffn.fc1.{suffix}"])


@pytest.mark.parametrize("quantization", ["nvfp4", "int8", "fp8_pb_wo"])
def test_build_rejects_other_quantization_formats_before_reading(tmp_path, quantization):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "test.bundle",
        family="seamless_m4t",
        task="text_generation",
        precision="fp16",
        quantization=quantization,
    )
    with pytest.raises(NotImplementedError, match="none or fp8"):
        build(request, None)
