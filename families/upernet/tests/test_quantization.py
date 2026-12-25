# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""upernet FP8 self-quantization: weight quantizer, scale table, context, calibration tool, engine."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.upernet import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from families.upernet.quantization import (  # noqa: E402
    calibrate_upernet,
    layer_kind,
    layer_names,
    quantize_fp8_weight,
    scale_key,
)

SMALL_CONFIG = {
    "hidden_size": 512,
    "backbone_config": {"embed_dim": 96, "depths": [2, 2, 18, 2], "num_heads": [3, 6, 12, 24],
                        "window_size": 7},
}


def _tiny_config():
    return {
        "hidden_size": 24,
        "backbone_config": {"embed_dim": 12, "depths": [2, 2, 2, 2], "num_heads": [3, 3, 6, 6],
                            "window_size": 3},
    }


def _tiny_weights(seed: int = 0) -> dict:
    """Only the tensors the quantization reads, with their checkpoint names and layouts."""
    rng = np.random.default_rng(seed)
    config = _tiny_config()
    embed = config["backbone_config"]["embed_dim"]
    weights = {"backbone.embeddings.patch_embeddings.projection.weight":
               rng.standard_normal((embed, 3, 4, 4)).astype(np.float32)}
    for stage, depth in enumerate(config["backbone_config"]["depths"]):
        width = embed << stage
        for block in range(depth):
            prefix = f"backbone.encoder.layers.{stage}.blocks.{block}"
            for leaf in ("attention.self.query", "attention.self.key", "attention.self.value"):
                weights[f"{prefix}.{leaf}.weight"] = rng.standard_normal((width, width)).astype(np.float32)
            weights[f"{prefix}.intermediate.dense.weight"] = rng.standard_normal((4 * width, width)).astype(np.float32)
            weights[f"{prefix}.output.dense.weight"] = rng.standard_normal((width, 4 * width)).astype(np.float32)
        if stage < 3:
            weights[f"backbone.encoder.layers.{stage}.downsample.reduction.weight"] = (
                rng.standard_normal((2 * width, 4 * width)).astype(np.float32))
    hidden = config["hidden_size"]
    for index in range(3):
        weights[f"decode_head.lateral_convs.{index}.conv.weight"] = (
            rng.standard_normal((hidden, embed << index, 1, 1)).astype(np.float32))
        weights[f"decode_head.fpn_convs.{index}.conv.weight"] = (
            rng.standard_normal((hidden, hidden, 3, 3)).astype(np.float32))
    weights["decode_head.bottleneck.conv.weight"] = (
        rng.standard_normal((hidden, (embed << 3) + 4 * hidden, 3, 3)).astype(np.float32))
    weights["decode_head.fpn_bottleneck.conv.weight"] = (
        rng.standard_normal((hidden, 4 * hidden, 3, 3)).astype(np.float32))
    return weights


def _all_scales(config, weights, value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in layer_names(config, weights)}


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


def test_layer_names_cover_the_swin_linears_and_the_dense_head_convolutions() -> None:
    names = layer_names(_tiny_config(), _tiny_weights())
    assert len(names) == 8 * 5 + 3 + 3 + 1 + 3 + 1
    assert not any("attention.output" in name or "psp_modules" in name or "classifier" in name
                   for name in names)
    assert layer_kind("backbone.encoder.layers.2.blocks.17.output.dense") == (
        "backbone.encoder.layers.N.blocks.N.output.dense")


def test_committed_scales_cover_every_layer_of_swin_small() -> None:
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("upernet-swin-c96-d2x2x18x2-n3x6x12x24-win7-h512-s512x512-")
        weights = {f"backbone.encoder.layers.{stage}.downsample.reduction.weight": 0
                   for stage in range(3)}
        assert set(scales) == set(layer_names(SMALL_CONFIG, weights))
        assert all(value is None or quantization.FP16_MIN_NORMAL <= value < 1 for value in scales.values())


def test_scale_key_names_the_model_config_and_weights() -> None:
    weights = _tiny_weights()
    key = scale_key(_tiny_config(), weights, 96, 80)
    assert key.startswith("upernet-swin-c12-d2x2x2x2-n3x3x6x6-win3-h24-s96x80-w")
    assert scale_key(_tiny_config(), _tiny_weights(seed=1), 96, 80) != key
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_upernet(_tiny_config(), weights, 96, 80, "fp8", precision="fp16")


def test_context_quantizes_the_loaded_weights(monkeypatch) -> None:
    config, weights = _tiny_config(), _tiny_weights()
    null = ("decode_head.fpn_bottleneck.conv",)
    monkeypatch.setattr(quantization, "load_activation_scales",
                        lambda *_: _all_scales(config, weights, null=null))
    context = calibrate_upernet(config, weights, 96, 80, "fp8", precision="fp16")
    assert set(context.scales) == set(layer_names(config, weights)) - set(null)
    query = context.scales["backbone.encoder.layers.0.blocks.0.attention.self.query"]
    assert query.weight.packed.shape == (12, 12) and query.weight.weight_scale.shape == (1,)
    conv = context.scales["decode_head.bottleneck.conv"]
    assert conv.weight.packed.shape == (24, 96 + 96, 3, 3) and conv.weight.weight_scale.shape == (24,)
    assert not context.should_quantize("decode_head.fpn_bottleneck.conv")


@pytest.mark.parametrize("change", ["missing", "unexpected", "quantized", "fp32", "int8"])
def test_context_refuses_bad_inputs(monkeypatch, change) -> None:
    config, weights = _tiny_config(), _tiny_weights()
    scales = _all_scales(config, weights)
    precision, method = "fp16", "fp8"
    if change == "missing":
        scales.pop("decode_head.bottleneck.conv")
    elif change == "unexpected":
        scales["decode_head.classifier"] = 0.02
    elif change == "quantized":
        weights["decode_head.bottleneck.conv.input_scale"] = np.ones(1, np.float32)
    elif change == "fp32":
        precision = "fp32"
    else:
        method = "int8"
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: scales)
    with pytest.raises((ValueError, NotImplementedError)):
        calibrate_upernet(config, weights, 96, 80, method, precision=precision)


def test_outlier_layers_become_null() -> None:
    scales = {f"backbone.encoder.layers.0.blocks.{block}.output.dense": 0.01 for block in range(4)}
    scales["backbone.encoder.layers.0.blocks.4.output.dense"] = 0.5
    scales["decode_head.bottleneck.conv"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == ["backbone.encoder.layers.0.blocks.4.output.dense"]
    assert table["decode_head.bottleneck.conv"] == 0.5


def test_split_indices_and_preprocess() -> None:
    calibration, held = calibrate_fp8_scales.split_indices(100, 10)
    assert len(calibration) == 10 and not set(calibration) & set(held)
    assert len(calibration) + len(held) == 100
    from PIL import Image

    image = Image.new("RGB", (7, 5), (255, 0, 128))
    array = calibrate_fp8_scales.preprocess(image, 4, 6, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert array.shape == (3, 4, 6) and array.dtype == np.float32
    np.testing.assert_allclose(array[:, 0, 0], [1.0, -1.0, 128 / 255 * 2 - 1], atol=1e-6)


def test_calibration_cli_has_fetch_and_calibrate(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(("fetch", args)))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", args)))
    monkeypatch.setattr("sys.argv", ["x", "fetch", "--out", str(tmp_path), "--count", "3"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr("sys.argv", ["x", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert calls == [("fetch", (tmp_path, 3)), ("calibrate", (tmp_path, tmp_path, 128))]


@pytest.mark.trt
def test_tiny_fp8_engine_runs_fp8_kernels_and_tracks_fp16(monkeypatch) -> None:
    import torch
    from transformers import SwinConfig, UperNetConfig, UperNetForSemanticSegmentation

    torch.manual_seed(7)
    backbone = SwinConfig(image_size=96, embed_dim=12, depths=[2, 2, 2, 2], num_heads=[3, 3, 6, 6],
                          window_size=3, out_features=["stage1", "stage2", "stage3", "stage4"],
                          hidden_act="gelu")
    config = UperNetConfig(backbone_config=backbone, hidden_size=24, num_labels=5,
                           pool_scales=[1, 2, 3, 6], use_auxiliary_head=False)
    hf_model = UperNetForSemanticSegmentation(config).eval()
    weights = {name: value.numpy() for name, value in hf_model.state_dict().items()}
    pixels = np.random.default_rng(3).normal(0, 0.5, (1, 3, 96, 80)).astype(np.float32)
    raw = config.to_dict()
    names = layer_names(raw, weights)
    modules = dict(hf_model.named_modules())
    amax = {}
    hooks = [modules[name].register_forward_pre_hook(
        lambda module, inputs, name=name: amax.__setitem__(name, float(inputs[0].abs().max())))
        for name in names]
    with torch.no_grad():
        hf_model(pixel_values=torch.from_numpy(pixels))
    for hook in hooks:
        hook.remove()
    monkeypatch.setattr(quantization, "load_activation_scales",
                        lambda *_: {name: amax[name] / 448 for name in names})
    context = calibrate_upernet(raw, weights, 96, 80, "fp8", precision="fp16")

    def fast_build(builder_config, quant_ctx):
        # Tactic search at the family level takes minutes; level 0 keeps this test short.
        quantization.configure_fp8_build(builder_config, quant_ctx)
        builder_config.builder_optimization_level = 0

    monkeypatch.setattr(model_module, "configure_fp8_build", fast_build)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    outputs = {}
    for label, quant in (("fp16", None), ("fp8", context)):
        engine = runtime.deserialize_cuda_engine(model_module.compile_engine(
            raw, weights, 96, 80, precision="fp16", quant=quant))
        if quant is not None:
            layers = json.loads(engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON))["Layers"]
            assert sum("fp8" in json.dumps(layer).lower() for layer in layers) >= len(names) // 2
        context_ = engine.create_execution_context()
        source = torch.from_numpy(pixels).cuda()
        logits = torch.empty((1, 5, 96, 80), device="cuda")
        context_.set_tensor_address("pixel_values", source.data_ptr())
        context_.set_tensor_address("logits", logits.data_ptr())
        assert context_.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = logits.cpu().numpy()
    assert np.isfinite(outputs["fp8"]).all()
    error = np.abs(outputs["fp8"] - outputs["fp16"]).max() / np.abs(outputs["fp16"]).max()
    assert error < 0.25
