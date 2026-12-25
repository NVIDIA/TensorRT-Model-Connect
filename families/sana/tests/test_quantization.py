# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from families.sana import calibrate_fp8_scales, quantization
from families.sana.model import build
from families.sana.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    RECIPE,
    FP8Linear,
    checkpoint_identity,
    load_activation_scales,
    quantize_denoiser,
    quantized_names,
    scale_key,
    weight_scale,
)
from tensorrt_model_connect import BuildRequest

PUBLISHED = SimpleNamespace(num_attention_heads=70, attention_head_dim=32, num_layers=20)


class _Block(torch.nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.ff = torch.nn.Module()
        self.ff.conv_inverted = torch.nn.Conv2d(width, 4 * width, 1)
        self.ff.conv_depth = torch.nn.Conv2d(4 * width, 4 * width, 3, padding=1, groups=4 * width)
        self.ff.conv_point = torch.nn.Conv2d(2 * width, width, 1, bias=False)
        self.attn1 = torch.nn.Module()
        for name in ("to_q", "to_k", "to_v"):
            setattr(self.attn1, name, torch.nn.Linear(width, width, bias=False))


class _Denoiser(torch.nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.config = SimpleNamespace(
            num_attention_heads=2, attention_head_dim=8, num_layers=layers
        )
        self.patch_embed = torch.nn.Module()
        self.patch_embed.proj = torch.nn.Conv2d(4, 16, 1)
        self.transformer_blocks = torch.nn.ModuleList(_Block() for _ in range(layers))


def _table(model, scales):
    identity = checkpoint_identity(model.patch_embed.proj.bias.detach())
    return {scale_key(model.config): {"identity": identity, "scales": scales}}


def _patch_table(monkeypatch, tmp_path, table):
    path = tmp_path / ACTIVATION_SCALES_FILENAME
    path.write_text(json.dumps(table))
    monkeypatch.setattr(quantization, "__file__", str(path))


def test_weight_scale_is_amax_over_448_with_a_floor():
    assert weight_scale(torch.tensor([[-896.0, 3.0]])) == pytest.approx(2.0)
    assert weight_scale(torch.zeros(2, 2)) == quantization.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        weight_scale(torch.tensor([[float("inf")]]))


def test_committed_scales_cover_the_recipe_of_the_published_checkpoint():
    table = json.loads(
        (quantization.Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    entry = table[scale_key(PUBLISHED)]
    assert len(entry["identity"]) == quantization.IDENTITY_VALUES
    names = quantized_names(PUBLISHED.num_layers)
    assert len(names) == PUBLISHED.num_layers * len(RECIPE)
    for name in names:
        value = entry["scales"][name]
        assert value is None or (np.isfinite(value) and value > 0)


def test_unknown_checkpoint_and_config_raise():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales("sana-h1-l1", [0.0] * 8)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales(scale_key(PUBLISHED), [0.0] * 8)


def test_quantize_denoiser_replaces_recipe_projections(monkeypatch, tmp_path):
    model = _Denoiser()
    names = quantized_names(2)
    scales = dict.fromkeys(names, 0.01)
    scales[names[1]] = None
    _patch_table(monkeypatch, tmp_path, _table(model, scales))
    quantized = quantize_denoiser(model, "fp8")
    assert quantized == [name for name in names if name != names[1]]
    modules = dict(model.named_modules())
    for name in names:
        assert isinstance(modules[name], FP8Linear) == (name != names[1])
    assert not isinstance(modules["transformer_blocks.0.ff.conv_depth"], FP8Linear)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), True])
def test_invalid_scales_are_rejected(monkeypatch, tmp_path, scale):
    model = _Denoiser()
    scales = dict.fromkeys(quantized_names(2), 0.01)
    scales[quantized_names(2)[0]] = scale
    _patch_table(monkeypatch, tmp_path, _table(model, scales))
    with pytest.raises(ValueError, match="finite and positive"):
        quantize_denoiser(model, "fp8")


def test_missing_scale_entry_and_other_quantizations_are_rejected(monkeypatch, tmp_path):
    model = _Denoiser()
    _patch_table(monkeypatch, tmp_path, _table(model, {}))
    with pytest.raises(ValueError, match="no entry"):
        quantize_denoiser(model, "fp8")
    with pytest.raises(ValueError, match="none or fp8"):
        quantize_denoiser(model, "nvfp4")


@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_fp8_projection_matches_the_original_within_fp8_error(kind):
    torch.manual_seed(0)
    if kind == "linear":
        module, x = torch.nn.Linear(32, 48), torch.randn(2, 5, 32)
    else:
        module, x = torch.nn.Conv2d(32, 48, 1), torch.randn(1, 32, 4, 6)
    expected = module(x)
    actual = FP8Linear(module, float(x.abs().max()) / FP8_E4M3_MAX)(x)
    assert actual.shape == expected.shape
    error = (actual - expected).norm() / expected.norm()
    assert 0 < error < 0.06


def test_only_dense_1x1_convolutions_are_accepted():
    with pytest.raises(ValueError, match="1x1"):
        FP8Linear(torch.nn.Conv2d(8, 8, 3), 0.1)
    with pytest.raises(ValueError, match="1x1"):
        FP8Linear(torch.nn.Conv2d(8, 8, 1, groups=8), 0.1)


def test_onnx_export_emits_tensorrt_fp8_quantize_pairs(tmp_path):
    import onnx

    module = FP8Linear(torch.nn.Conv2d(16, 32, 1), 0.01)
    path = tmp_path / "fp8.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.eval(),
            (torch.randn(1, 16, 2, 2),),
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["x"],
            output_names=["y"],
        )
    ops = [node.op_type for node in onnx.load(str(path)).graph.node]
    assert ops.count("TRT_FP8QuantizeLinear") == 2
    assert ops.count("TRT_FP8DequantizeLinear") == 2


def test_calibration_records_block_projections_and_null_for_silent_inputs():
    assert calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.attn1.to_q", torch.nn.Linear(2, 2)
    )
    assert calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.ff.conv_point", torch.nn.Conv2d(2, 2, 1)
    )
    assert not calibrate_fp8_scales.calibratable(
        "transformer_blocks.0.ff.conv_depth", torch.nn.Conv2d(2, 2, 3, groups=2)
    )
    assert not calibrate_fp8_scales.calibratable(
        "caption_projection.linear_1", torch.nn.Linear(2, 2)
    )
    assert calibrate_fp8_scales.scale_table({"b": 896.0, "a": 0.0}) == {"a": None, "b": 2.0}
    assert len(set(calibrate_fp8_scales.PROMPTS)) == len(calibrate_fp8_scales.PROMPTS) >= 32


def test_fp8_requires_bf16(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="sana",
        task="text_to_image",
        precision="bf16",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="requires precision=bf16"):
        build(replace(request, precision="fp32"), None)
    with pytest.raises(NotImplementedError, match="FP8 from BF16"):
        build(replace(request, quantization="nvfp4"), None)
