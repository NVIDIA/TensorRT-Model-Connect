# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the RF-DETR backbone: scales, recipe, table and a tiny engine."""

import json
import statistics
from pathlib import Path

import numpy as np
import pytest

from families.rf_detr import calibrate_fp8_scales as calib
from families.rf_detr import quantization as q

from .test_precision import CFG, cosine, random_weights, run_engine

TABLE = json.loads((Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text())
BASE_CFG = dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, input_size=560)


def _scales(cfg, value=0.05):
    return {name: value for name in q.projections(cfg)}


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).standard_normal((32, 16)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    with pytest.raises(ValueError, match="amax"):
        q.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_committed_table_covers_every_projection_of_the_base_checkpoint():
    assert len(TABLE) == 1
    ((key, scales),) = TABLE.items()
    assert key == "rf_detr-h384-l12-n6-s560"
    assert sorted(scales) == sorted(q.projections(BASE_CFG))
    assert len(scales) == 72
    for stem in q.LAYER_PROJECTIONS:
        kind = [v for name, v in scales.items() if name.endswith(stem) and v is not None]
        assert all(np.isfinite(v) and v > 0 for v in kind)
        assert max(kind) <= q.OUTLIER_RATIO * statistics.median(kind)


def test_scale_key_names_model_config():
    weights = random_weights()
    assert q.scale_key(CFG) == "rf_detr-h64-l4-n4-s560"
    assert q.scale_key({**CFG, "input_size": 512}) != q.scale_key(CFG)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.quant_context(weights, CFG, "fp8")


def test_context_quantizes_the_recipe_and_refuses_bad_tables():
    weights = random_weights()
    scales = _scales(CFG)
    scales["encoder.layer.1.mlp.fc2"] = None
    ctx = q.quant_context(weights, CFG, "fp8", scales)
    assert len(ctx.projections) == 6 * CFG["num_hidden_layers"] - 1
    assert ctx.matmul("encoder.layer.1.mlp.fc2") is None
    assert ctx.matmul("encoder.layer.0.attention.attention.query") is not None
    with pytest.raises(NotImplementedError, match="fp8"):
        q.quant_context(weights, CFG, "nvfp4", scales)
    missing = dict(scales)
    del missing["encoder.layer.0.mlp.fc1"]
    with pytest.raises(ValueError, match="does not match"):
        q.quant_context(weights, CFG, "fp8", missing)
    for bad in (0.0, float("inf"), -1.0, "0.1", True):
        with pytest.raises(ValueError, match="finite positive"):
            q.quant_context(weights, CFG, "fp8", dict(scales, **{"encoder.layer.0.mlp.fc1": bad}))
    quantized = dict(weights, **{"encoder.layer.0.mlp.fc1.weight_scale": np.ones(1)})
    with pytest.raises(ValueError, match="already quantized"):
        q.quant_context(quantized, CFG, "fp8", scales)


def test_calibration_name_map_rows_and_outliers():
    assert (
        calib.projection_name("model.backbone.backbone.encoder.layer.3.attention.attention.key")
        == "encoder.layer.3.attention.attention.key"
    )
    assert calib.projection_name("model.backbone.backbone.encoder.layer.3.mlp.fc2") == (
        "encoder.layer.3.mlp.fc2"
    )
    assert calib.projection_name("model.decoder.layers.0.mlp.fc1") is None
    assert calib.projection_name("model.backbone.backbone.encoder.layer.3.mlp.fc2.x") is None
    assert not calib.is_calibration_row(0) and not calib.is_calibration_row(calib.EVAL_STRIDE)
    assert calib.is_calibration_row(1)
    scales = _scales(CFG, 1.0)
    scales["encoder.layer.2.mlp.fc2"] = 30.0
    marked = calib.mark_outliers(scales)
    assert marked["encoder.layer.2.mlp.fc2"] is None
    assert sum(v is None for v in marked.values()) == 1


@pytest.mark.gpu
def test_tiny_fp8_engine_has_fp8_layers_and_tracks_fp16():
    pytest.importorskip("torch")
    import tensorrt as trt

    from families.rf_detr.model import build_engine

    weights = random_weights()
    pixels = np.random.default_rng(1).standard_normal((1, 3, 560, 560)).astype(np.float32)
    ctx = q.quant_context(weights, CFG, "fp8", _scales(CFG, 0.05))
    plan = build_engine(weights, CFG, precision="fp16", quant=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "Float8" in info
    reference = run_engine(build_engine(weights, CFG, precision="fp16"), pixels)
    quantized = run_engine(plan, pixels)
    for name, value in quantized.items():
        assert np.isfinite(value).all()
        assert cosine(value, reference[name]) > 0.98
