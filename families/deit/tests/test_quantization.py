# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeiT FP8 self-quantization: weight scales, scale table, refusals, tool and a tiny engine."""

import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.deit import calibrate_fp8_scales, quantization
from families.deit.model import build
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

from .test_precision import _CFG, _random_weights, _run


def _table(cfg, weights, value=0.02):
    return {
        quantization.scale_key(cfg, weights): dict.fromkeys(quantization.projections(cfg), value)
    }


def test_weight_scale_round_trip():
    weight = np.random.default_rng(1).standard_normal((16, 32)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4 + 1e-6


def test_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_quantized_projections_leave_the_attention_output_unquantized():
    names = quantization.projections(_CFG)
    assert len(names) == _CFG.layers * 5
    assert not any(name.endswith("attention.output.dense") for name in names)


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the committed scale table is empty"
    names = [
        f"deit.encoder.layer.{layer}.{stem}"
        for layer in range(12)
        for stem in quantization.LAYER_PROJECTIONS
    ]
    for key, scales in table.items():
        assert key.startswith("deit-h768-l12-i3072-p16-s384-w")
        assert sorted(scales) == sorted(names)
        assert all(math.isfinite(value) and value > 0 for value in scales.values())
        # q, k and v read the same layer-norm output, so they share one scale.
        for layer in range(12):
            prefix = f"deit.encoder.layer.{layer}.attention.attention"
            assert scales[f"{prefix}.query"] == scales[f"{prefix}.key"] == scales[f"{prefix}.value"]


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quantize(_CFG, _random_weights(), "fp8")


@pytest.mark.parametrize("change", ["drop", "extra", "zero", "nan", "string"])
def test_invalid_tables_are_rejected(monkeypatch, change):
    weights = _random_weights()
    table = _table(_CFG, weights)
    scales = next(iter(table.values()))
    name = "deit.encoder.layer.0.output.dense"
    if change == "drop":
        del scales[name]
    elif change == "extra":
        scales["deit.encoder.layer.0.attention.output.dense"] = 0.02
    else:
        scales[name] = {"zero": 0.0, "nan": float("nan"), "string": "0.02"}[change]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError, match="scale"):
        quantization.quantize(_CFG, weights, "fp8")


def test_only_fp8_is_supported():
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.quantize(_CFG, _random_weights(), "nvfp4")


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    quantization.check_not_quantized(tmp_path)


def test_fp8_on_the_fp32_graph_fails_before_opening_the_checkpoint(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path / "missing",
        output_path=tmp_path / "model.bundle",
        family="deit",
        task="image_to_class_scores",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="requires precision=fp16"):
        build(request, None)


def test_calibration_records_the_largest_input():
    torch = pytest.importorskip("torch")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(3, 2)
            self.device = torch.device("cpu")

        def forward(self, pixel_values):
            return self.first(pixel_values)

    def processor(images, return_tensors):
        return {"pixel_values": torch.tensor(images, dtype=torch.float32)}

    amax = calibrate_fp8_scales.collect_amax(
        _Model(), processor, [[1.0, -5.0, 2.0], [0.5, 0.5, 3.0]], ["first"]
    )
    assert amax == {"first": 5.0}


def test_calibration_images_and_cli(tmp_path, monkeypatch):
    from PIL import Image

    for index, label in enumerate((7, 999)):
        Image.new("L", (8, 8), 255).save(tmp_path / f"img_{index:04d}.jpg")
        (tmp_path / f"img_{index:04d}.cls").write_text(str(label))
    pictures, labels = calibrate_fp8_scales.load_images(tmp_path, 0, 5)
    assert labels == [7, 999] and pictures[0].mode == "RGB"

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch", lambda *args: calls.append(("fetch", *args)))
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", *args))
    )
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path), "--count", "4"])
    calibrate_fp8_scales.main(
        ["calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)]
    )
    assert calls == [("fetch", tmp_path, 4), ("calibrate", tmp_path, tmp_path, 500)]


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_tracks_the_fp32_engine(monkeypatch):
    pytest.importorskip("torch")
    import tensorrt as trt

    from families.deit import graph

    weights = _random_weights()
    table = _table(_CFG, weights)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    context = quantization.quantize(_CFG, weights, "fp8")
    pixels = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
    plan = graph.serialize(weights, _CFG, verbose=False, dtype=np.float16, quant=context)
    reference = _run(graph.serialize(weights, _CFG, verbose=False), pixels)
    logits = _run(plan, pixels)
    assert np.isfinite(logits).all()
    cosine = float(
        (logits * reference).sum() / (np.linalg.norm(logits) * np.linalg.norm(reference))
    )
    assert cosine > 0.99, cosine

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower() or "e4m3" in info.lower()
