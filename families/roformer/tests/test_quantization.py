# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoFormer FP8 self-quantization: weight quantizer, scale table, build options, tiny engine."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.roformer import calibrate_fp8_scales as calibration
from families.roformer import checkpoint as ckpt_mod, model as model_mod, quantization as Q
from tensorrt_model_connect import BuildRequest

from .test_checkpoint_and_model import _write_minimal_checkpoint

HIDDEN, INTER, LAYERS, HEADS = 64, 128, 2, 4
_TINY = {
    "vocab_size": 16,
    "embedding_size": HIDDEN,
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "intermediate_size": INTER,
}


@pytest.fixture
def tiny(tmp_path: Path):
    """A small checkpoint on disk and its config and weights as the build loads them."""
    _write_minimal_checkpoint(tmp_path, config_overrides=_TINY)
    config = ckpt_mod.load_config(tmp_path)
    return config, ckpt_mod.load_weights(tmp_path, config), tmp_path


def _table(config, value=0.02, null=()):
    return {
        name: (None if name in null else value) for name in Q.module_names(config.num_hidden_layers)
    }


def _patch(monkeypatch, table):
    monkeypatch.setattr(Q, "load_activation_scales", lambda _key: table)


def test_quantize_fp8_weight_scale_and_bytes():
    weight = np.random.default_rng(0).standard_normal((48, 32)).astype(np.float32)
    packed, scale = Q.quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07  # e4m3 half step
    with pytest.raises(ValueError, match="amax"):
        Q.quantize_fp8_weight(np.zeros((2, 2), np.float32))


def test_module_and_projection_names():
    names = Q.module_names(6)
    assert len(names) == 36 and names[0] == "layer.0.attention.self.query"
    assert "layer.5.attention.output.dense" in names
    assert Q.projection_name("roformer.encoder.layer.3.output.dense") == "layer.3.output.dense"
    assert Q.projection_name("roformer.encoder.layer.3.attention.output.dense") == (
        "layer.3.attention.output.dense"
    )
    for other in (
        "roformer.encoder.layer.3.output.LayerNorm",
        "roformer.embeddings_project",
        "cls.predictions.transform.dense",
        "cls.predictions.decoder",
        "roformer.encoder.layer.x.output.dense",
        "roformer.encoder.layer",
        "roformer.encoder.layer.0",
    ):
        assert Q.projection_name(other) is None


def test_scale_key_names_config_and_weights(tiny, tmp_path_factory):
    config, weights, _ = tiny
    key = Q.scale_key(config, weights)
    assert key.startswith(f"roformer-h{HIDDEN}-l{LAYERS}-i{INTER}-n{HEADS}-v16-w")
    weights = dict(weights)
    query = "roformer.encoder.layer.0.attention.self.query.weight"
    weights[query] = weights[query] * 2
    assert Q.scale_key(config, weights) != key


def test_committed_scales_cover_the_supported_model():
    path = Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert any(key.startswith("roformer-h768-l6-i3072-n12-v586-") for key in table)
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert list(scales) == Q.module_names(layers), key
        assert all(value is None or value > 0 for value in scales.values()), key


def test_unknown_model_is_refused(tiny):
    config, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        Q.quantize_roformer(config, weights, "fp8", precision="fp32")


def test_context_quantizes_every_projection(tiny, monkeypatch):
    config, weights, _ = tiny
    _patch(monkeypatch, _table(config))
    ctx = Q.quantize_roformer(config, weights, "fp8", precision="fp32")
    assert len(ctx.projections) == LAYERS * len(Q.PROJECTIONS)
    module = "roformer.encoder.layer.1.intermediate.dense"
    entry = ctx.projections[module]
    assert entry.input_scale == pytest.approx(0.02)
    assert entry.packed.shape == (INTER, HIDDEN)
    assert np.array_equal(entry.packed, Q.quantize_fp8_weight(weights[f"{module}.weight"])[0])
    assert ctx.should_quantize("roformer.encoder.layer.0.attention.output.dense")
    assert not ctx.should_quantize("cls.predictions.transform.dense")


def test_null_entry_stays_float32(tiny, monkeypatch):
    config, weights, _ = tiny
    _patch(monkeypatch, _table(config, null=("layer.1.output.dense",)))
    ctx = Q.quantize_roformer(config, weights, "fp8", precision="fp32")
    assert not ctx.should_quantize("roformer.encoder.layer.1.output.dense")
    assert len(ctx.projections) == LAYERS * len(Q.PROJECTIONS) - 1


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t.pop("layer.0.intermediate.dense"), r"layer\.0\.intermediate\.dense"),
        (lambda t: t.update({"layer.9.output.dense": 0.02}), r"layer\.9\.output\.dense"),
        (lambda t: t.update({"layer.1.attention.self.key": 0.0}), "finite and positive"),
        (lambda t: t.update({"layer.1.attention.self.key": float("nan")}), "finite and positive"),
        (lambda t: t.update({"layer.1.attention.self.key": True}), "finite and positive"),
    ],
)
def test_bad_scale_table_is_refused(tiny, monkeypatch, edit, match):
    config, weights, _ = tiny
    table = _table(config)
    edit(table)
    _patch(monkeypatch, table)
    with pytest.raises(ValueError, match=match):
        Q.quantize_roformer(config, weights, "fp8", precision="fp32")


def test_fp8_needs_fp32_precision_and_fp8_format(tiny, monkeypatch):
    config, weights, _ = tiny
    _patch(monkeypatch, _table(config))
    with pytest.raises(ValueError, match="precision fp32"):
        Q.quantize_roformer(config, weights, "fp8", precision="fp16")
    with pytest.raises(NotImplementedError, match="quantization"):
        Q.quantize_roformer(config, weights, "nvfp4", precision="fp32")


def _request(model_dir: Path, **overrides) -> BuildRequest:
    values = {
        "model_dir": model_dir,
        "output_path": model_dir / "out.bundle",
        "family": "roformer",
        "task": "masked_text_to_token_scores",
        "precision": "fp32",
        "max_sequence_length": 8,
        "quantization": "fp8",
    }
    values.update(overrides)
    return BuildRequest(**values)


_WRITER = SimpleNamespace(
    set_header=lambda **_k: None, add_bytes=lambda *_a: None, add_json=lambda *_a: None
)


@pytest.mark.parametrize(
    "overrides, error, match",
    [
        ({"quantization": "nvfp4"}, NotImplementedError, "quantization"),
        ({"precision": "fp16"}, ValueError, "precision fp32"),
        ({"precision": "bf16"}, ValueError, "precision fp32"),
    ],
)
def test_build_refuses_other_formats_and_precisions(tiny, monkeypatch, overrides, error, match):
    *_, model_dir = tiny
    monkeypatch.setattr(model_mod, "load_weights", lambda *_: pytest.fail("must fail first"))
    with pytest.raises(error, match=match):
        model_mod.build(_request(model_dir, **overrides), _WRITER)


@pytest.mark.parametrize("marker", ["config", "hf_quant_config"])
def test_build_refuses_an_already_quantized_checkpoint(tiny, marker):
    *_, model_dir = tiny
    if marker == "config":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        raw["quantization_config"] = {"quant_method": "modelopt"}
        (model_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    else:
        (model_dir / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        model_mod.build(_request(model_dir), _WRITER)


def test_build_refuses_an_uncalibrated_model(tiny):
    *_, model_dir = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        model_mod.build(_request(model_dir), _WRITER)


# --- calibration tool ----------------------------------------------------------------------


def test_outlier_scales_become_null():
    scales = {f"layer.{i}.output.dense": 0.01 for i in range(6)}
    scales |= {f"layer.{i}.intermediate.dense": 0.02 for i in range(6)}
    scales["layer.3.output.dense"] = 0.5
    table, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["layer.3.output.dense"] and table["layer.3.output.dense"] is None
    assert table["layer.2.output.dense"] == 0.01 and table["layer.3.intermediate.dense"] == 0.02


def test_frame_and_mask_body():
    assert calibration.frame([2, 5, 6, 7, 3], 4, 3) == [2, 5, 6, 3]
    assert calibration.frame([2, 5, 3], 4, 3) == [2, 5, 3]
    ids = [2] + [5] * 20 + [3]
    masked = calibration.mask_body(ids, 4, random.Random(0))
    assert masked[0] == 2 and masked[-1] == 3
    assert masked.count(4) == 3  # 15% of 20 body tokens
    assert calibration.mask_body([2, 3], 4, random.Random(0)) == [2, 3]


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])


# --- tiny engine ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_runs_fp8_gemms(tiny, monkeypatch):
    trt = pytest.importorskip("tensorrt")
    config, weights, _ = tiny
    _patch(monkeypatch, _table(config, value=0.01))
    ctx = Q.quantize_roformer(config, weights, "fp8", precision="fp32")
    plan = model_mod.build_engine(config, weights, 16, "fp32", False, ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "Float8" in info or "e4m3" in info.lower()
