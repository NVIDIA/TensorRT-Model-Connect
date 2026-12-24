# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the BLIP-2 OPT decoder: recipe, scale table and a tiny engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("ml_dtypes")

from families.blip2 import calibrate_scales, quantization as q  # noqa: E402

from .test_precision import LENGTH, decoder_inputs, run_plan, tiny_model  # noqa: E402

CHECKPOINT_TEXT = dict(hidden_size=2560, num_hidden_layers=32, ffn_dim=10240)


def _table():
    path = Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def _tiny_scales(config, value=8.0 / 448):
    layers = config["text_config"]["num_hidden_layers"]
    return {f"layer.{layer}.{stem}": value for layer in range(layers) for _, stem in q.PROJECTIONS}


def _with_table(monkeypatch, tmp_path, config, weights, scales):
    tensor = weights[q.IDENTITY_TENSOR]
    table = {q.scale_key(config["text_config"]): dict(identity=q.identity(tensor), scales=scales)}
    (tmp_path / q.ACTIVATION_SCALES_FILENAME).write_text(json.dumps(table))
    monkeypatch.setattr(q, "__file__", str(tmp_path / "quantization.py"))


def test_weight_scale_and_round_trip():
    import ml_dtypes

    weight = np.random.default_rng(0).normal(0, 0.02, (64, 32)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / q.FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the relative error is at most 2**-4.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2**-4 + scale * 2**-9)


def test_zero_weight_gets_the_scale_floor_and_nonfinite_weight_raises():
    packed, scale = q.quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == q.WEIGHT_SCALE_FLOOR and not packed.any()
    with pytest.raises(ValueError, match="nonfinite"):
        q.quantize_fp8_weight(np.full((4, 16), np.inf, np.float32))


def test_committed_table_covers_every_projection_of_the_checkpoint():
    table = _table()
    entry = table[q.scale_key(CHECKPOINT_TEXT)]
    assert len(entry["identity"]) == q.IDENTITY_VALUES
    expected = {f"layer.{layer}.{stem}" for layer in range(32) for _, stem in q.PROJECTIONS}
    assert set(entry["scales"]) == expected
    values = [value for value in entry["scales"].values() if value is not None]
    assert values and all(np.isfinite(value) and value > 0 for value in values)


def test_unknown_config_and_other_checkpoint_are_refused():
    other = np.ones(8, np.float32)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.load_activation_scales(dict(CHECKPOINT_TEXT, num_hidden_layers=24), other)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.load_activation_scales(CHECKPOINT_TEXT, other)


def test_recipe_skips_null_entries_and_rejects_bad_ones(monkeypatch, tmp_path):
    weights, config = tiny_model()
    scales = _tiny_scales(config)
    scales["layer.1.fc2"] = None
    _with_table(monkeypatch, tmp_path, config, weights, scales)
    ctx = q.decoder_quantization(config, weights, "fp8")
    assert "layer.1.fc2" not in ctx.input_scales
    assert len(ctx.input_scales) == len(scales) - 1
    # q, k and v stay fp16: the builder asks for them, the recipe has no scale for them.
    weight = np.ones((4, 4), np.float32)
    assert all(
        ctx.matmul(f"layer.0.{stem}", weight) is None for stem in ("q_proj", "k_proj", "v_proj")
    )
    assert ctx.matmul("layer.0.fc1", weight) is not None
    for bad in (0.0, -1.0, float("nan"), True):
        _with_table(monkeypatch, tmp_path, config, weights, dict(scales, **{"layer.0.fc1": bad}))
        with pytest.raises(ValueError, match="finite and positive"):
            q.decoder_quantization(config, weights, "fp8")
    del scales["layer.0.out_proj"]
    _with_table(monkeypatch, tmp_path, config, weights, scales)
    with pytest.raises(ValueError, match="no entry for layer.0.out_proj"):
        q.decoder_quantization(config, weights, "fp8")


def test_wrong_quantization_and_quantized_checkpoint_are_refused():
    weights, config = tiny_model()
    with pytest.raises(ValueError, match="none or fp8"):
        q.decoder_quantization(config, weights, "nvfp4")
    quantized = dict(config, text_config=dict(config["text_config"], quantization_config={}))
    quantized["quantization_config"] = {"quant_method": "modelopt"}
    with pytest.raises(ValueError, match="already quantized"):
        q.decoder_quantization(quantized, weights, "fp8")


@pytest.mark.parametrize(
    ("precision", "quantization", "error", "match"),
    [
        ("fp32", "fp8", NotImplementedError, "requires precision fp16"),
        ("fp16", "nvfp4", ValueError, "none or fp8"),
    ],
)
def test_build_request_checks_run_before_loading(precision, quantization, error, match, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.blip2.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "unused.bundle",
        "blip2",
        "images_text_to_text",
        precision,
        quantization=quantization,
    )
    with pytest.raises(error, match=match):
        build(request, object())


def test_calibration_names_and_outliers():
    prefix = "language_model.model.decoder.layers.3."
    assert calibrate_scales.projection_name(prefix + "self_attn.out_proj") == "layer.3.out_proj"
    assert calibrate_scales.projection_name(prefix + "fc2") == "layer.3.fc2"
    assert calibrate_scales.projection_name(prefix + "fc2.input_quantizer") is None
    assert calibrate_scales.projection_name(prefix + "self_attn.q_proj") is None
    assert calibrate_scales.projection_name("vision_model.encoder.layers.3.mlp.fc2") is None
    scales = {f"layer.{i}.{stem}": 1.0 for i in range(4) for _, stem in q.PROJECTIONS}
    scales["layer.2.fc2"] = 25.0
    marked = calibrate_scales.drop_outliers(scales)
    assert marked["layer.2.fc2"] is None
    assert sum(value is None for value in marked.values()) == 1


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_tracks_fp16():
    """A tiny FP8 decoder builds with FP8 GEMMs and gives the fp16 decoder's logits closely."""
    pytest.importorskip("torch")
    import tensorrt as trt

    from families.blip2.builders import build_decoder

    weights, config = tiny_model()
    inputs = decoder_inputs(config)
    reference = run_plan(
        build_decoder(weights, config, LENGTH, precision="fp16"), inputs, ["logits"]
    )["logits"]
    ctx = q.QuantContext(_tiny_scales(config))
    plan = build_decoder(weights, config, LENGTH, precision="fp16", quant=ctx)
    logits = run_plan(plan, inputs, ["logits"])["logits"]
    assert np.isfinite(logits).all()
    a, b = reference.reshape(-1).astype(np.float64), logits.reshape(-1).astype(np.float64)
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) > 0.99
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "Float8" in layers or "fp8" in layers.lower()
