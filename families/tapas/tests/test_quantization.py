# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TAPAS FP8 self-quantization: weight quantizer, scale table, build options, tiny engine."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.tapas import calibrate_fp8_scales as calibration
from families.tapas import model as model_mod
from families.tapas import quantization as Q
from families.tapas.config import AGGREGATION_LABELS

from .test_model import HEADS, HIDDEN, INTER, LAYERS, TINY, VOCAB, _request, tiny_weights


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
    assert Q.projection_name("tapas.encoder.layer.3.output.dense") == "layer.3.output.dense"
    for other in (
        "tapas.encoder.layer.3.output.LayerNorm",
        "tapas.pooler.dense",
        "aggregation_classifier",
        "tapas.encoder.layer.x.output.dense",
        "tapas.encoder.layer.0",
    ):
        assert Q.projection_name(other) is None


def test_scale_key_names_config_and_weights():
    weights = tiny_weights()
    key = Q.scale_key(TINY, weights)
    assert key.startswith(f"tapas-h{HIDDEN}-l{LAYERS}-i{INTER}-n{HEADS}-v{VOCAB}-w")
    query = "tapas.encoder.layer.0.attention.self.query.weight"
    weights[query] = weights[query] * 2
    assert Q.scale_key(TINY, weights) != key


def test_committed_scales_cover_the_supported_model():
    path = Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert any(key.startswith("tapas-h768-l12-i3072-n12-v30522-") for key in table)
    for key, scales in table.items():
        layers = int(key.split("-l")[1].split("-")[0])
        assert list(scales) == Q.module_names(layers), key
        assert all(value is None or value > 0 for value in scales.values()), key


def test_unknown_model_is_refused():
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        Q.quantize_tapas(TINY, tiny_weights(), "fp8", precision="fp16")


def test_context_quantizes_every_projection(monkeypatch):
    weights = tiny_weights()
    _patch(monkeypatch, _table())
    ctx = Q.quantize_tapas(TINY, weights, "fp8", precision="fp16")
    assert len(ctx.projections) == LAYERS * len(Q.PROJECTIONS)
    module = "tapas.encoder.layer.1.intermediate.dense"
    entry = ctx.projections[module]
    assert entry.input_scale == pytest.approx(0.02)
    assert entry.packed.shape == (INTER, HIDDEN)
    assert np.array_equal(entry.packed, Q.quantize_fp8_weight(weights[f"{module}.weight"])[0])
    assert ctx.should_quantize("tapas.encoder.layer.0.attention.output.dense")
    assert not ctx.should_quantize("tapas.pooler.dense")
    assert not ctx.should_quantize("aggregation_classifier")


def test_null_entry_stays_unquantized(monkeypatch):
    _patch(monkeypatch, _table(null=("layer.1.output.dense",)))
    ctx = Q.quantize_tapas(TINY, tiny_weights(), "fp8", precision="fp16")
    assert not ctx.should_quantize("tapas.encoder.layer.1.output.dense")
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
def test_bad_scale_table_is_refused(monkeypatch, edit, match):
    table = _table()
    edit(table)
    _patch(monkeypatch, table)
    with pytest.raises(ValueError, match=match):
        Q.quantize_tapas(TINY, tiny_weights(), "fp8", precision="fp16")


def test_fp8_needs_fp16_precision_and_fp8_format(monkeypatch):
    _patch(monkeypatch, _table())
    with pytest.raises(NotImplementedError, match="precision fp16"):
        Q.quantize_tapas(TINY, tiny_weights(), "fp8", precision="fp32")
    with pytest.raises(NotImplementedError, match="quantization"):
        Q.quantize_tapas(TINY, tiny_weights(), "nvfp4", precision="fp16")


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "fp32"}, "precision fp16"),
    ],
)
def test_build_refuses_other_formats_and_precisions(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        model_mod.build(_request(tmp_path, **changes), None)


def _tiny_config_file(root: Path, **extra):
    config = {
        "model_type": "tapas",
        "architectures": ["TapasForQuestionAnswering"],
        "num_aggregation_labels": 4,
        "no_aggregation_label_index": 0,
        "aggregation_labels": dict(zip(map(str, range(4)), AGGREGATION_LABELS)),
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "max_position_embeddings": 32,
        "max_num_rows": 8,
        "max_num_columns": 4,
        **extra,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("marker", ["config", "hf_quant_config"])
def test_build_refuses_an_already_quantized_checkpoint(tmp_path, marker):
    if marker == "config":
        _tiny_config_file(tmp_path, quantization_config={"quant_method": "modelopt"})
    else:
        _tiny_config_file(tmp_path)
        (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    request = replace(_request(tmp_path, quantization="fp8"), max_sequence_length=16)
    with pytest.raises(ValueError, match="already quantized"):
        model_mod.build(request, None)


# --- calibration tool ----------------------------------------------------------------------


def test_outlier_scales_become_null():
    scales = {f"layer.{i}.output.dense": 0.01 for i in range(6)}
    scales |= {f"layer.{i}.intermediate.dense": 0.02 for i in range(6)}
    scales["layer.3.output.dense"] = 0.5
    table, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["layer.3.output.dense"] and table["layer.3.output.dense"] is None
    assert table["layer.2.output.dense"] == 0.01 and table["layer.3.intermediate.dense"] == 0.02


def test_calibration_encodes_like_the_engine():
    pytest.importorskip("pandas")

    class Tokenizer:
        def __call__(self, **kwargs):
            return kwargs

    row = {"question": "q?", "table": {"header": ["a", "b"], "rows": [["1", "2"]]}}
    encoded = calibration.encode(Tokenizer(), row)
    assert encoded["queries"] == "q?" and list(encoded["table"].columns) == ["a", "b"]
    assert encoded["padding"] == "max_length" and encoded["max_length"] == 512
    assert encoded["truncation"] is True


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])


# --- tiny engine ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_runs_fp8_gemms(monkeypatch):
    trt = pytest.importorskip("tensorrt")
    weights = tiny_weights()
    _patch(monkeypatch, _table(value=0.01))
    ctx = Q.quantize_tapas(TINY, weights, "fp8", precision="fp16")
    plan = model_mod._build_engine(TINY, weights, 16, False, "fp16", ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "Float8" in info or "e4m3" in info.lower()
