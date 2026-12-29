# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest

from families.ultrabert import calibrate_fp8_scales as calibration
from families.ultrabert import quantization as q

VELA3_KEY = "ultrabert-h1024-l24-i3072-n8-kv8-v49160-w2.7673e+03-2.5348e+04"


def _cfg(layers=2):
    return dict(
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=50,
    )


def _weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    width, inner = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * width // cfg["num_attention_heads"]
    shapes = {
        "self_attn.q_proj": (width, width),
        "self_attn.k_proj": (kv, width),
        "self_attn.v_proj": (kv, width),
        "self_attn.o_proj": (width, width),
        "mlp.gate_proj": (inner, width),
        "mlp.up_proj": (inner, width),
        "mlp.down_proj": (width, inner),
    }
    weights = {"norm.weight": np.ones(width, np.float32)}
    for layer in range(cfg["num_hidden_layers"]):
        for stem, shape in shapes.items():
            weights[f"layers.{layer}.{stem}.weight"] = rng.normal(0, 0.05, shape).astype(np.float32)
    return weights


def _table(cfg, value=0.01):
    return {name: value for name in q.module_names(cfg["num_hidden_layers"])}


def test_weight_quantization_round_trip():
    import ml_dtypes

    weight = np.random.default_rng(1).normal(0, 0.1, (32, 48)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative step 2**-3 at most, half of it after rounding.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2**-4 + scale * 2**-9)


@pytest.mark.parametrize("weight", [np.zeros((4, 4)), np.ones(4), np.zeros((0, 4))])
def test_weight_quantization_rejects_unusable_weights(weight):
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(weight)


def test_module_names_cover_every_projection():
    names = q.module_names(24)
    assert len(names) == 24 * 7 == len(set(names))
    assert names[:2] == ["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj"]
    assert names[-1] == "layers.23.mlp.down_proj"


def test_committed_table_covers_the_vela3_backbone():
    table = json.loads(
        (Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text(encoding="utf-8")
    )
    assert set(table) == {VELA3_KEY}
    entry = table[VELA3_KEY]
    assert list(entry) == q.module_names(24)
    skipped = sorted(name for name, value in entry.items() if value is None)
    assert skipped == ["layers.0.mlp.down_proj", "layers.14.mlp.down_proj"]
    assert all(value > 0 for value in entry.values() if value is not None)


def test_quantize_uses_every_stored_scale(monkeypatch):
    cfg = _cfg()
    weights = _weights(cfg)
    table = _table(cfg)
    table["layers.1.mlp.down_proj"] = None
    monkeypatch.setattr(q, "load_activation_scales", lambda key: table)
    ctx = q.quantize_ultrabert(cfg, weights, "fp8", precision="fp16")
    assert set(ctx.projections) == set(table) - {"layers.1.mlp.down_proj"}
    assert not ctx.should_quantize("layers.1.mlp.down_proj")
    entry = ctx.projections["layers.0.self_attn.q_proj"]
    assert entry.input_scale == 0.01
    assert entry.weight_scale == pytest.approx(
        float(np.abs(weights["layers.0.self_attn.q_proj.weight"]).max()) / 448
    )


def test_unknown_model_config_asks_for_calibration():
    cfg = _cfg()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.quantize_ultrabert(cfg, _weights(cfg), "fp8", precision="fp16")


@pytest.mark.parametrize(
    "change",
    [
        lambda table: table.pop("layers.0.mlp.up_proj"),
        lambda table: table.update({"layers.9.mlp.up_proj": 0.1}),
        lambda table: table.update({"layers.0.mlp.up_proj": 0.0}),
        lambda table: table.update({"layers.0.mlp.up_proj": True}),
        lambda table: table.update({"layers.0.mlp.up_proj": float("nan")}),
    ],
)
def test_table_mismatch_is_rejected(monkeypatch, change):
    cfg = _cfg()
    table = _table(cfg)
    change(table)
    monkeypatch.setattr(q, "load_activation_scales", lambda key: table)
    with pytest.raises(ValueError):
        q.quantize_ultrabert(cfg, _weights(cfg), "fp8", precision="fp16")


def test_all_null_table_is_rejected(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(q, "load_activation_scales", lambda key: _table(cfg, None))
    with pytest.raises(RuntimeError):
        q.quantize_ultrabert(cfg, _weights(cfg), "fp8", precision="fp16")


@pytest.mark.parametrize(("fmt", "precision"), [("fp8", "fp32"), ("nvfp4", "fp16")])
def test_unsupported_format_or_precision(fmt, precision):
    cfg = _cfg()
    with pytest.raises(NotImplementedError):
        q.quantize_ultrabert(cfg, _weights(cfg), fmt, precision=precision)


def test_scale_key_tracks_model_config_and_weights():
    cfg = _cfg()
    weights = _weights(cfg)
    key = q.scale_key(cfg, weights)
    assert key.startswith("ultrabert-h64-l2-i96-n4-kv2-v50-w")
    assert q.scale_key(cfg, _weights(cfg, seed=1)) != key
    assert q.scale_key(dict(cfg, intermediate_size=128), weights) != key


def test_quantized_checkpoint_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8"}})
    )
    with pytest.raises(ValueError, match="already quantized"):
        q.reject_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    q.reject_quantized_checkpoint(tmp_path)


def test_calibration_nulls_outliers_and_requires_every_projection():
    names = q.module_names(3)
    amax = {name: 2.0 for name in names}
    amax["layers.1.mlp.down_proj"] = 100.0
    table = calibration.scales_from_amax(amax, 3)
    assert list(table) == names
    assert table["layers.1.mlp.down_proj"] is None
    assert table["layers.0.mlp.down_proj"] == pytest.approx(2.0 / 448)
    amax.pop("layers.2.self_attn.v_proj")
    with pytest.raises(ValueError, match="layers.2.self_attn.v_proj"):
        calibration.scales_from_amax(amax, 3)


def test_calibration_collects_question_strings():
    found = []
    calibration._strings({"a": ["short", "a full router question here"], "b": {"c": 3}}, found)
    assert found == ["a full router question here"]


@pytest.mark.gpu
def test_tiny_fp8_engine_runs_fp8_gemms(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from families.ultrabert.model import build_engine

    from .test_model import TINY, _run, _tiny_weights

    weights = _tiny_weights(TINY)
    cfg = dict(TINY)
    monkeypatch.setattr(q, "load_activation_scales", lambda key: _table(cfg, 8.0 / 448))
    ctx = q.quantize_ultrabert(cfg, weights, "fp8", precision="fp16")
    plan = build_engine(weights, cfg, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert '"FP8"' in layers
    ids = [3, 0, 49, 7, 7, 12, 5]
    fp8 = _run(plan, ids)
    fp16 = _run(build_engine(weights, cfg, precision="fp16"), ids)
    assert np.isfinite(fp8).all()
    cosine = (fp8 * fp16).sum(-1) / (np.linalg.norm(fp8, axis=-1) * np.linalg.norm(fp16, axis=-1))
    assert cosine.min() > 0.98
