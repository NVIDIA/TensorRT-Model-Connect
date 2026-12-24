# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLAVA FP8 self-quantization: weight scales, scale table, refusals and the calibration tool."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.flava import calibrate_fp8_scales, quantization
from families.flava.model import build, build_engine
from tensorrt_model_connect import BuildRequest

CFG = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "intermediate_size": 3072,
    "patch_size": 16,
    "image_size": 224,
}


def _weights(rng=None):
    """Small stand-in tensors under every name the quantizer and the scale key read."""
    rng = rng or np.random.default_rng(0)
    weights = {
        "flava.image_model.embeddings.position_embeddings": rng.standard_normal((1, 5, 4)).astype(
            np.float32
        ),
    }
    for name in quantization.projections(CFG):
        weights[f"{name}.weight"] = rng.standard_normal((8, 4)).astype(np.float32)
    return weights


def _table(weights, value=0.01):
    return {
        quantization.scale_key(CFG, weights): dict.fromkeys(quantization.projections(CFG), value)
    }


def test_weight_scale_round_trip():
    weight = np.random.default_rng(1).standard_normal((16, 32)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the relative step is at most 2**-3 near the top.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4 + 1e-6


def test_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_every_encoder_projection_is_quantized():
    names = quantization.projections(CFG)
    assert len(names) == len(set(names)) == 12 * 6
    assert "flava.image_model.encoder.layer.0.attention.output.dense" in names
    assert "flava.image_model.encoder.layer.11.output.dense" in names


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the committed scale table is empty"
    for key, scales in table.items():
        assert key.startswith("flava-h768-l12-i3072-p16-s224-w")
        assert list(scales) == quantization.projections(CFG)
        assert all(math.isfinite(value) and value > 0 for value in scales.values())
        # query, key and value read the same layer-norm output, so they share one scale.
        for layer in range(12):
            prefix = f"flava.image_model.encoder.layer.{layer}.attention.attention"
            assert scales[f"{prefix}.query"] == scales[f"{prefix}.key"] == scales[f"{prefix}.value"]


def test_quantize_pairs_weights_with_the_stored_scales(monkeypatch):
    weights = _weights()
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: _table(weights)[key])
    context = quantization.quantize(weights, CFG, "fp8")
    assert sorted(context.projections) == sorted(quantization.projections(CFG))
    entry = context.projections["flava.image_model.encoder.layer.3.intermediate.dense"]
    assert entry.input_scale == 0.01
    assert entry.packed.shape == (8, 4)


def test_null_scale_keeps_a_projection_unquantized(monkeypatch):
    weights = _weights()
    table = _table(weights)
    name = "flava.image_model.encoder.layer.5.output.dense"
    next(iter(table.values()))[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    context = quantization.quantize(weights, CFG, "fp8")
    assert name not in context.projections
    assert len(context.projections) == 12 * 6 - 1


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quantize(_weights(np.random.default_rng(7)), CFG, "fp8")


@pytest.mark.parametrize("change", ["drop", "extra", "zero", "nan", "string"])
def test_invalid_tables_are_rejected(monkeypatch, change):
    weights = _weights()
    table = _table(weights)
    scales = next(iter(table.values()))
    name = "flava.image_model.encoder.layer.0.output.dense"
    if change == "drop":
        del scales[name]
    elif change == "extra":
        scales["flava.image_model.encoder.layer.12.output.dense"] = 0.01
    else:
        scales[name] = {"zero": 0.0, "nan": float("nan"), "string": "0.01"}[change]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError, match="scale"):
        quantization.quantize(weights, CFG, "fp8")


def test_only_fp8_is_supported():
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.quantize(_weights(), CFG, "nvfp4")


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    quantization.check_not_quantized(tmp_path)


def test_fp8_requires_the_fp16_graph(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "flava", "image_to_embedding", "fp32"
    )
    with pytest.raises(NotImplementedError, match="requires precision=fp16"):
        build(replace(request, quantization="fp8"), None)
    with pytest.raises(ValueError, match="fp16 graph only"):
        build_engine({}, {}, precision="fp32", quant=object())


def test_calibration_records_the_largest_input():
    torch = pytest.importorskip("torch")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_model = torch.nn.Linear(3, 2)
            self.device = torch.device("cpu")

        def get_image_features(self, pixel_values):
            return self.image_model(pixel_values)

    def processor(images, return_tensors):
        return {"pixel_values": torch.tensor(images, dtype=torch.float32)}

    amax = calibrate_fp8_scales.collect_amax(
        _Model(), processor, [[1.0, -5.0, 2.0], [0.5, 0.5, 3.0]], ["flava.image_model"]
    )
    assert amax == {"flava.image_model": 5.0}


def test_calibration_images_and_cli(tmp_path, monkeypatch):
    from PIL import Image

    for index, label in enumerate((11, 0)):
        Image.new("L", (8, 8), 255).save(tmp_path / f"img_{index:04d}.jpg")
        (tmp_path / f"img_{index:04d}.cls").write_text(str(label))
    pictures, labels = calibrate_fp8_scales.load_images(tmp_path, 0, 5)
    assert labels == [11, 0] and pictures[0].mode == "RGB"
    assert calibrate_fp8_scales.module_name("flava.image_model.x") == "image_model.x"

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch", lambda *args: calls.append(("fetch", *args)))
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", *args))
    )
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path), "--count", "20"])
    calibrate_fp8_scales.main(
        ["calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)]
    )
    assert calls == [("fetch", tmp_path, 20), ("calibrate", tmp_path, tmp_path, 500)]
