# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.glm4v import calibrate_scales, quantization
from families.glm4v.model import build

CONFIG = {"text_config": {"hidden_size": 4096, "num_hidden_layers": 40, "intermediate_size": 13696}}


def committed():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text())


def test_scale_file_covers_every_projection():
    table = committed()
    assert list(table) == [quantization.scale_key(CONFIG)]
    scales = table[quantization.scale_key(CONFIG)]["scales"]
    names = {f"layer.{i}.{stem}" for i in range(40) for _, stem in quantization.PROJECTIONS}
    assert set(scales) == names
    assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values())


def test_recipe():
    entry = committed()[quantization.scale_key(CONFIG)]
    norm = np.asarray(entry["final_norm_head"], np.float32)
    recipe = quantization.text_quantization(CONFIG, norm, "fp8")
    quantized = {k for k, v in entry["scales"].items() if v is not None}
    assert set(recipe.input_scales) == quantized
    assert len(quantized) >= len(entry["scales"]) - 2
    for name in ("int8", "nvfp4"):
        with pytest.raises(ValueError, match="none or fp8"):
            quantization.text_quantization(CONFIG, norm, name)


def test_other_checkpoint_is_refused():
    norm = np.ones(8, np.float32)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.text_quantization(CONFIG, norm, "fp8")
    other = {"text_config": {**CONFIG["text_config"], "num_hidden_layers": 2}}
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.text_quantization(other, norm, "fp8")


def test_invalid_scale_is_refused(monkeypatch):
    entry = committed()[quantization.scale_key(CONFIG)]
    scales = dict(entry["scales"])
    scales["layer.0.w_q"] = -1.0
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *a: scales)
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.text_quantization(CONFIG, np.zeros(8), "fp8")
    del scales["layer.0.w_q"]
    with pytest.raises(ValueError, match="no entry for layer.0.w_q"):
        quantization.text_quantization(CONFIG, np.zeros(8), "fp8")


def test_fp8_weight():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 64)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    import torch

    values = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    np.testing.assert_allclose(values, weight, rtol=0.07, atol=scale)
    _, zero = quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert zero == quantization.WEIGHT_SCALE_FLOOR


def test_build_requires_bf16_and_known_quantization(tmp_path):
    for extra, message in (
        ({"precision": "fp32", "quantization": "fp8"}, "requires --precision bf16"),
        ({"precision": "bf16", "quantization": "nvfp4"}, "none or fp8"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="glm4v",
            task="images_text_to_text",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


def test_calibration_names_and_outliers():
    name = "model.language_model.layers.7.mlp.gate_up_proj"
    assert calibrate_scales.projection_name(name) == "layer.7.w_gate_up"
    assert calibrate_scales.projection_name("model.visual.blocks.0.mlp.down_proj") is None
    assert calibrate_scales.projection_name(name + ".lora") is None
    scales = {f"layer.{i}.w_down": 1.0 for i in range(5)}
    scales["layer.4.w_down"] = 25.0
    for _, stem in quantization.PROJECTIONS[:-1]:
        scales[f"layer.0.{stem}"] = 1.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.4.w_down"] is None and kept["layer.3.w_down"] == 1.0
