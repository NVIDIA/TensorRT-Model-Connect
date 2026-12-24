# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization: weight scales, the stored table, calibration helpers, a tiny engine."""

import json

import ml_dtypes
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest
from families.colqwen2 import calibrate_fp8_scales as calibration
from families.colqwen2 import quantization as q
from families.colqwen2.model import build

CONFIG = {
    "vlm_config": {
        "text_config": {"hidden_size": 1536, "num_hidden_layers": 28, "intermediate_size": 8960},
        "vision_config": {"embed_dim": 1280, "depth": 32},
    }
}


def test_weight_scale_and_round_trip():
    weight = np.linspace(-3, 3, 64, dtype=np.float32).reshape(4, 16)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(3 / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 3 * 2**-4


def test_zero_weight_keeps_a_finite_scale():
    packed, scale = q.quantize_fp8_weight(np.zeros((2, 16), np.float32))
    assert scale == q.WEIGHT_SCALE_FLOOR and not packed.any()


def test_committed_table_quantizes_the_decoder_only():
    table = q.load_activation_scales(CONFIG)
    names = q.projections(CONFIG)
    assert sorted(table) == sorted(names)
    text = [name for name in names if name.startswith(q.TEXT_PREFIX)]
    vision = [name for name in names if name.startswith(q.VISION_PREFIX)]
    assert all(table[name] is None for name in vision)
    quantized = [name for name in text if table[name] is not None]
    assert len(quantized) >= len(text) - 4
    assert all(np.isfinite(table[name]) and table[name] > 0 for name in quantized)


def test_unknown_model_config_names_the_tool():
    other = json.loads(json.dumps(CONFIG))
    other["vlm_config"]["text_config"]["num_hidden_layers"] = 2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(other)


def test_context_checks_table_and_checkpoint():
    names = q.projections(CONFIG)
    weights = {f"{name}.weight": np.ones((16, 16), np.float32) for name in names}
    table = {name: 0.5 for name in names}
    context = q.make_quant_context(weights, CONFIG, "fp8", table)
    assert len(context.input_scales) == len(names)
    with pytest.raises(ValueError, match="does not match"):
        q.make_quant_context(weights, CONFIG, "fp8", dict(list(table.items())[1:]))
    with pytest.raises(ValueError, match="already quantized"):
        q.make_quant_context({**weights, "x.weight_scale": 1}, CONFIG, "fp8", table)
    with pytest.raises(ValueError, match="finite and positive"):
        q.make_quant_context(weights, CONFIG, "fp8", {**table, names[0]: 0.0})
    with pytest.raises(NotImplementedError, match="fp8"):
        q.make_quant_context(weights, CONFIG, "int8", table)
    skipped = q.make_quant_context(weights, CONFIG, "fp8", {**table, names[0]: None})
    assert not skipped.should_quantize(names[0]) and skipped.should_quantize(names[1])


def test_fp8_needs_bf16(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="colqwen2",
        task="multi_vector_retrieval",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="bf16"):
        build(request, None)


def test_calibration_table_marks_outliers_and_recipe():
    names = q.projections(CONFIG)
    amax = {name: 448.0 for name in names}
    outlier = f"{q.TEXT_PREFIX}.1.mlp.down_proj"
    amax[outlier] = 448.0 * 100
    table = calibration.scale_table(amax, names, lambda name: name.startswith(q.TEXT_PREFIX))
    assert table[outlier] is None
    assert table[f"{q.TEXT_PREFIX}.0.mlp.down_proj"] == 1.0
    assert table[f"{q.VISION_PREFIX}.0.mlp.fc1"] is None
    with pytest.raises(RuntimeError, match="no input"):
        calibration.scale_table({}, names, lambda name: True)
    assert calibration.checkpoint_name("vlm.model.language_model.layers.0.mlp.up_proj") == (
        "vlm.language_model.layers.0.mlp.up_proj"
    )
    with pytest.raises(SystemExit):
        calibration.main(["calibrate"])


def test_tiny_fp8_engine_runs_fp8_gemms():
    torch = pytest.importorskip("torch")
    import tensorrt as trt
    from families.colqwen2.model import compile_engine
    from families.colqwen2.tests.tiny import run_engine, text_inputs, tiny_model

    config, weights = tiny_model()
    names = [n for n in q.projections(config, vision=False)]
    table = {name: 0.05 for name in names}
    table.update({name: None for name in q.projections(config) if name not in table})
    context = q.make_quant_context(weights, config, "fp8", table)
    features = torch.randn(16, 64)
    results = {}
    for name, quant in (("bf16", None), ("fp8", context)):
        plan = compile_engine(
            weights, config, "text", capacity=48, image_size=32, precision="bf16", quant=quant
        )
        inputs = dict(text_inputs(33), image_features=features)
        results[name] = run_engine(plan, inputs)["embeddings"][0, :33]
        if quant is not None:
            engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
            info = engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
            assert "Fp8" in info or "fp8" in info.lower()
    assert torch.isfinite(results["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(results["bf16"], results["fp8"])
    assert cosine.mean() > 0.95, cosine.mean()
