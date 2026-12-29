# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Splinter FP8 self-quantization: weight quantizer, scale table, build options, tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.splinter import calibrate_fp8_scales as calibration
from families.splinter import model as model_mod
from families.splinter import quantization as Q
from tensorrt_model_connect import BuildRequest

from .test_model import _CONFIG, HEADS, HIDDEN, INTER, LAYERS, VOCAB, _weights


@pytest.fixture
def tiny(tmp_path: Path):
    """A small checkpoint on disk and its config and weights as the build loads them."""
    torch = pytest.importorskip("torch")
    (tmp_path / "config.json").write_text(json.dumps(_CONFIG), encoding="utf-8")
    weights = _weights()
    torch.save(
        {f"splinter.{name}": torch.from_numpy(value) for name, value in weights.items()},
        tmp_path / "pytorch_model.bin",
    )
    return model_mod.resolve(tmp_path, 16), weights, tmp_path


def _table(value=0.02, null=()):
    return {name: (None if name in null else value) for name in Q.module_names(LAYERS)}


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
    names = Q.module_names(12)
    assert len(names) == 72 and names[0] == "layer.0.attention.self.query"
    assert "layer.11.attention.output.dense" in names
    assert Q.projection_name("encoder.layer.3.output.dense") == "layer.3.output.dense"
    assert Q.projection_name("splinter.encoder.layer.3.attention.output.dense") == (
        "layer.3.attention.output.dense"
    )
    for other in (
        "encoder.layer.3.output.LayerNorm",
        "splinter.embeddings.word_embeddings",
        "encoder.layer.x.output.dense",
        "encoder.layer",
        "encoder.layer.0",
    ):
        assert Q.projection_name(other) is None


def test_scale_key_names_config_and_weights(tiny):
    cfg, weights, _ = tiny
    key = Q.scale_key(cfg, weights)
    assert key.startswith(f"splinter-h{HIDDEN}-l{LAYERS}-i{INTER}-n{HEADS}-v{VOCAB}-w")
    weights = dict(weights)
    query = "encoder.layer.0.attention.self.query.weight"
    weights[query] = weights[query] * 2
    assert Q.scale_key(cfg, weights) != key


def test_committed_scales_cover_the_supported_model():
    path = Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert any(key.startswith("splinter-h768-l12-i3072-n12-v28996-") for key in table)
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert list(scales) == Q.module_names(layers), key
        assert all(value is None or value > 0 for value in scales.values()), key


def test_unknown_model_is_refused(tiny):
    cfg, weights, _ = tiny
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        Q.quantize_splinter(cfg, weights, "fp8", precision="fp16")


def test_context_quantizes_every_projection(tiny, monkeypatch):
    cfg, weights, _ = tiny
    _patch(monkeypatch, _table())
    ctx = Q.quantize_splinter(cfg, weights, "fp8", precision="fp16")
    assert len(ctx.projections) == LAYERS * len(Q.PROJECTIONS)
    module = "encoder.layer.1.intermediate.dense"
    entry = ctx.projections[module]
    assert entry.input_scale == pytest.approx(0.02)
    assert entry.packed.shape == (INTER, HIDDEN)
    assert np.array_equal(entry.packed, Q.quantize_fp8_weight(weights[f"{module}.weight"])[0])
    assert ctx.should_quantize("encoder.layer.0.attention.output.dense")
    assert not ctx.should_quantize("embeddings.word_embeddings")


def test_null_entry_stays_unquantized(tiny, monkeypatch):
    cfg, weights, _ = tiny
    _patch(monkeypatch, _table(null=("layer.1.output.dense",)))
    ctx = Q.quantize_splinter(cfg, weights, "fp8", precision="fp16")
    assert not ctx.should_quantize("encoder.layer.1.output.dense")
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
    cfg, weights, _ = tiny
    table = _table()
    edit(table)
    _patch(monkeypatch, table)
    with pytest.raises(ValueError, match=match):
        Q.quantize_splinter(cfg, weights, "fp8", precision="fp16")


def test_fp8_needs_fp16_precision_and_fp8_format(tiny, monkeypatch):
    cfg, weights, _ = tiny
    _patch(monkeypatch, _table())
    with pytest.raises(NotImplementedError, match="precision fp16"):
        Q.quantize_splinter(cfg, weights, "fp8", precision="fp32")
    with pytest.raises(NotImplementedError, match="quantization"):
        Q.quantize_splinter(cfg, weights, "nvfp4", precision="fp16")


def _request(model_dir: Path, **overrides) -> BuildRequest:
    values = {
        "model_dir": model_dir,
        "output_path": model_dir / "out.bundle",
        "family": "splinter",
        "task": "text_to_token_features",
        "precision": "fp16",
        "max_sequence_length": 16,
        "quantization": "fp8",
    }
    values.update(overrides)
    return BuildRequest(**values)


_WRITER = SimpleNamespace(
    set_header=lambda **_k: None, add_bytes=lambda *_a: None, add_json=lambda *_a: None
)


@pytest.mark.parametrize(
    "overrides, match",
    [({"quantization": "nvfp4"}, "quantization"), ({"precision": "fp32"}, "precision fp16")],
)
def test_build_refuses_other_formats_and_precisions(tmp_path, overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        model_mod.build(_request(tmp_path, **overrides), _WRITER)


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


def test_frame_keeps_the_final_separator():
    assert calibration.frame([5, 6], [7, 8, 9], 6, 1, 2) == [1, 5, 6, 2, 7, 2]
    assert calibration.frame([5], [7], 8, 1, 2) == [1, 5, 2, 7, 2]


def test_calibration_lengths_alternate_between_profiles():
    class Tokenizer:
        cls_token_id, sep_token_id = 1, 2

        @staticmethod
        def encode(text, add_special_tokens=False):
            return [3] * len(text)

    rows = [("q", "c" * 1000)] * 4
    assert [len(ids) for ids in calibration.calibration_ids(Tokenizer, rows)] == [64, 512, 64, 512]


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])


# --- tiny engine ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_runs_fp8_gemms(tiny, monkeypatch):
    trt = pytest.importorskip("tensorrt")
    cfg, weights, _ = tiny
    _patch(monkeypatch, _table(value=0.01))
    ctx = Q.quantize_splinter(cfg, weights, "fp8", precision="fp16")
    plan = model_mod.build_engine(weights, cfg, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "Float8" in info or "e4m3" in info.lower()
