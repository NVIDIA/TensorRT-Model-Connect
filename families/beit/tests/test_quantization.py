# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEiT FP8 self-quantization: weight scales, scale table, refusals and the calibration tool."""

import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.beit import calibrate_fp8_scales, quantization
from families.beit.model import build
from tensorrt_model_connect import BuildRequest


def _weights(rng=None):
    """Small stand-in tensors under every name the quantizer and the scale key read."""
    rng = rng or np.random.default_rng(0)
    weights = {
        "beit.embeddings.position_embeddings": rng.standard_normal((1, 5, 4)).astype(np.float32),
    }
    for layer in range(12):
        for stem in (
            "attention.attention.query",
            "attention.attention.key",
            "attention.attention.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ):
            name = f"beit.encoder.layer.{layer}.{stem}.weight"
            weights[name] = rng.standard_normal((8, 4)).astype(np.float32)
    return weights


def _table(weights, value=0.01):
    return {quantization.scale_key(weights): dict.fromkeys(quantization.projections(), value)}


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
    names = quantization.projections()
    assert len(names) == len(set(names)) == 12 * 6
    assert "beit.encoder.layer.0.attention.output.dense" in names
    assert "beit.encoder.layer.11.output.dense" in names


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the committed scale table is empty"
    for key, scales in table.items():
        assert key.startswith("beit-h768-l12-i3072-p16-s224-w")
        assert sorted(scales) == sorted(quantization.projections())
        assert all(math.isfinite(value) and value > 0 for value in scales.values())
        # q, k and v read the same layer-norm output, so they share one scale.
        for layer in range(12):
            prefix = f"beit.encoder.layer.{layer}.attention.attention"
            assert scales[f"{prefix}.query"] == scales[f"{prefix}.key"] == scales[f"{prefix}.value"]


def test_quantize_pairs_weights_with_the_stored_scales(monkeypatch):
    weights = _weights()
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: _table(weights)[key])
    context = quantization.quantize(weights, "fp8")
    assert sorted(context.projections) == sorted(quantization.projections())
    entry = context.projections["beit.encoder.layer.3.intermediate.dense"]
    assert entry.input_scale == 0.01
    assert entry.packed.shape == (8, 4)


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quantize(_weights(np.random.default_rng(7)), "fp8")


@pytest.mark.parametrize("change", ["drop", "extra", "zero", "nan", "string"])
def test_invalid_tables_are_rejected(monkeypatch, change):
    weights = _weights()
    table = _table(weights)
    scales = next(iter(table.values()))
    name = "beit.encoder.layer.0.output.dense"
    if change == "drop":
        del scales[name]
    elif change == "extra":
        scales["beit.encoder.layer.12.output.dense"] = 0.01
    else:
        scales[name] = {"zero": 0.0, "nan": float("nan"), "string": "0.01"}[change]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError, match="scale"):
        quantization.quantize(weights, "fp8")


def test_only_fp8_is_supported():
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.quantize(_weights(), "nvfp4")


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    quantization.check_not_quantized(tmp_path)


@pytest.mark.parametrize(
    ("precision", "quant", "message"),
    [("fp32", "fp8", "requires precision=fp16"), ("fp16", "nvfp4", "fp8 or none")],
)
def test_unsupported_quantized_builds_fail_before_loading_weights(
    tmp_path, precision, quant, message
):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="beit",
        task="image_to_class_scores",
        precision=precision,
        quantization=quant,
    )
    with pytest.raises(ValueError, match=message):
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

    for index, label in enumerate((11, 0)):
        Image.new("L", (8, 8), 255).save(tmp_path / f"doc_{index:04d}.png")
        (tmp_path / f"doc_{index:04d}.cls").write_text(str(label))
    pictures, labels = calibrate_fp8_scales.load_images(tmp_path)
    assert labels == [11, 0] and pictures[0].mode == "RGB"

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch", lambda out: calls.append(("fetch", out)))
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", *args))
    )
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path)])
    calibrate_fp8_scales.main(
        ["calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path), "--limit", "3"]
    )
    assert calls == [("fetch", tmp_path), ("calibrate", tmp_path, tmp_path, 3)]
