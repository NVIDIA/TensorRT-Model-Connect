# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the InstructBLIP Flan-T5 model: recipe, scale table and tiny engines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("ml_dtypes")

from families.instructblip import calibrate_scales, quantization as q  # noqa: E402

from .test_precision import CACHE, QFORMER, SOURCE, run_plan, tiny_model  # noqa: E402

CHECKPOINT_TEXT = dict(d_model=2048, num_layers=24, num_decoder_layers=24, d_ff=5120)


def _table():
    path = Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def _tiny_scales(config, value=8.0 / 448):
    return dict.fromkeys(q.module_names(config["text_config"]), value)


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
    entry = _table()[q.scale_key(CHECKPOINT_TEXT)]
    assert len(entry["identity"]) == q.IDENTITY_VALUES
    assert set(entry["scales"]) == set(q.module_names(CHECKPOINT_TEXT))
    assert len(entry["scales"]) == 15 * 24
    values = [value for value in entry["scales"].values() if value is not None]
    assert len(values) >= len(entry["scales"]) - 4
    assert all(np.isfinite(value) and value > 0 for value in values)


def test_unknown_config_and_other_checkpoint_are_refused():
    other = np.ones(8, np.float32)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.load_activation_scales(dict(CHECKPOINT_TEXT, num_layers=12), other)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        q.load_activation_scales(CHECKPOINT_TEXT, other)


def test_recipe_skips_null_entries_and_rejects_bad_ones(monkeypatch, tmp_path):
    config, weights = tiny_model()
    scales = _tiny_scales(config)
    scales["encoder.wo.1"] = None
    _with_table(monkeypatch, tmp_path, config, weights, scales)
    ctx = q.language_quantization(config, weights, "fp8")
    assert "language_model.encoder.block.1.layer.1.DenseReluDense.wo" not in ctx.input_scales
    assert len(ctx.input_scales) == len(scales) - 1
    import tensorrt as trt

    weight = np.ones((4, 4), np.float32)
    # Attention output projections and everything outside the language model stay unquantized.
    for name in (
        "language_model.encoder.block.0.layer.0.SelfAttention.o",
        "language_model.decoder.block.0.layer.1.EncDecAttention.o",
        "language_model.lm_head",
        "qformer.encoder.layer.0.attention.attention.query",
    ):
        assert ctx.matmul(name, weight, trt.bfloat16) is None
    name = "language_model.decoder.block.0.layer.1.EncDecAttention.q"
    assert ctx.matmul(name, weight, trt.bfloat16) is not None
    with pytest.raises(ValueError, match="bf16"):
        ctx.matmul(name, weight, trt.float16)
    for bad in (0.0, -1.0, float("nan"), True):
        _with_table(monkeypatch, tmp_path, config, weights, dict(scales, **{"cross.q.0": bad}))
        with pytest.raises(ValueError, match="finite and positive"):
            q.language_quantization(config, weights, "fp8")
    del scales["decoder.wo.0"]
    _with_table(monkeypatch, tmp_path, config, weights, scales)
    with pytest.raises(ValueError, match="no entry for decoder.wo.0"):
        q.language_quantization(config, weights, "fp8")


def test_wrong_quantization_and_quantized_checkpoint_are_refused():
    config, weights = tiny_model()
    with pytest.raises(ValueError, match="none or fp8"):
        q.language_quantization(config, weights, "nvfp4")
    quantized = dict(config, quantization_config={"quant_method": "modelopt"})
    with pytest.raises(ValueError, match="already quantized"):
        q.language_quantization(quantized, weights, "fp8")


@pytest.mark.parametrize(
    ("precision", "quantization", "match"),
    [("fp32", "fp8", "requires the bf16"), ("bf16", "nvfp4", "none or fp8")],
)
def test_build_request_checks_run_before_loading(precision, quantization, match, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.instructblip.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "unused.bundle",
        "instructblip",
        "vision_language_generation",
        precision,
        quantization=quantization,
    )
    with pytest.raises(NotImplementedError, match=match):
        build(request, object())


def test_calibration_outliers():
    scales = {q.scale_name(stem, block): 1.0 for stem in q.PROJECTIONS for block in range(4)}
    scales["encoder.wo.2"] = 25.0
    marked = calibrate_scales.drop_outliers(scales)
    assert marked["encoder.wo.2"] is None
    assert sum(value is None for value in marked.values()) == 1


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engines_track_bf16():
    """Tiny FP8 engines build with FP8 GEMMs and give the bf16 engines' outputs closely."""
    pytest.importorskip("torch")
    import tensorrt as trt

    from families.instructblip.model import compile_engine

    config, weights = tiny_model()
    rng = np.random.default_rng(1)
    inputs = {
        "pixel_values": rng.normal(0, 0.5, (1, 3, 16, 16)).astype(np.float32),
        "qformer_ids": rng.integers(0, 53, QFORMER).astype(np.int32),
        "qformer_mask": np.array([1] * 5 + [0] * 3, np.float32),
        "text_ids": rng.integers(0, 71, SOURCE - 4).astype(np.int32),
        "source_mask": np.array([1] * 10 + [0] * 6, np.float32),
    }
    scales = dict.fromkeys(q.module_names(config["text_config"]).values(), 8.0 / 448)
    results, plans = {}, {}
    for label, quant in (("bf16", None), ("fp8", q.QuantContext(scales))):
        plans[label] = [
            compile_engine(
                config, weights, SOURCE, QFORMER, CACHE, mode, precision="bf16", quant=quant
            )
            for mode in ("encoder", "decoder")
        ]
        encoded = run_plan(plans[label][0], inputs)
        state = {name: value for name, value in encoded.items() if name.startswith("cross_")}
        state.update(
            {
                f"past_{kind}_{layer}": np.zeros((CACHE, 32), np.float32)
                for layer in range(2)
                for kind in "kv"
            }
        )
        step = run_plan(
            plans[label][1],
            {
                **state,
                "input_ids": np.array([5], np.int32),
                "position": np.array([0], np.int32),
                "source_mask": inputs["source_mask"],
            },
        )
        results[label] = np.concatenate([encoded["cross_k_1"].ravel(), step["logits"].ravel()])
    a, b = (results[label].astype(np.float64) for label in ("bf16", "fp8"))
    assert np.isfinite(b).all()
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) > 0.99
    for plan in plans["fp8"]:
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        layers = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        assert "Float8" in layers or "fp8" in layers.lower()
