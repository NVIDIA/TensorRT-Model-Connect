# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.xlstm import quantization
from families.xlstm.tests.tiny import run_plan, write_checkpoint
from tools.variant_coverage import covers_variant


def test_fp8_weight_round_trip():
    torch = pytest.importorskip("torch")
    weight = np.random.default_rng(3).standard_normal((32, 48)).astype(np.float32)
    data, scale = quantization.quantize_fp8_weight(weight)
    assert data.dtype == np.uint8 and data.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = torch.from_numpy(data).view(torch.float8_e4m3fn).float().numpy() * scale
    # e4m3 keeps 3 mantissa bits: half a step is at most 1/16 of the value, plus subnormals.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scale * 2.0**-9)
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max())


@pytest.mark.parametrize("value", [0.0, np.inf, np.nan])
def test_fp8_weight_needs_a_finite_positive_maximum(value):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="xlstm"):
        quantization.quantize_fp8_weight(np.full((4, 4), value, dtype=np.float32))


def test_input_scale():
    assert quantization.InputScale(896.0).scale == 2.0
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="xlstm"):
            quantization.InputScale(value)


def test_calibration_sequences():
    def encode(text):
        return [len(word) + 3 for word in text.split()]

    config = SimpleNamespace(bos=0, prepend_bos=True)
    paragraphs = quantization._paragraphs()
    assert len(paragraphs) >= 20
    sequences = quantization.calibration_sequences(encode, config, 4000)
    assert len(sequences) == len(paragraphs) + 1
    assert all(ids[0] == 0 and len(ids) > 10 for ids in sequences)
    assert sequences[-1][1:] == [token for ids in sequences[:-1] for token in ids[1:]]
    short = quantization.calibration_sequences(encode, config, 8)
    assert {len(ids) for ids in short} == {8}
    plain = quantization.calibration_sequences(
        encode, SimpleNamespace(bos=0, prepend_bos=False), 50
    )
    assert plain[0] == encode(paragraphs[0])[:50]
    with pytest.raises(ValueError, match="xlstm"):
        quantization.calibration_sequences(encode, config, 1)


def test_select_input_scales_keeps_outliers_in_bf16():
    from families.xlstm.network import INPUT_KINDS, input_names

    config = SimpleNamespace(layers=4)
    amax = {name: 2.0 for name in input_names(config)}
    amax["backbone.blocks.3.ffn.proj_down"] = 2.0 * quantization.OUTLIER_RATIO + 1.0
    amax["backbone.blocks.1.mlstm_layer.in"] = 2.0 * quantization.OUTLIER_RATIO
    scales = quantization.select_input_scales(amax, config)
    assert len(input_names(config)) == 4 * len(INPUT_KINDS)
    assert set(scales) == set(amax) - {"backbone.blocks.3.ffn.proj_down"}
    assert scales["backbone.blocks.0.ffn.in"].scale == pytest.approx(2.0 / 448.0)
    del amax["backbone.blocks.2.ffn.in"]
    with pytest.raises(RuntimeError, match="backbone.blocks.2.ffn.in"):
        quantization.select_input_scales(amax, config)


@covers_variant(precision="bf16", quantization="fp8")
@pytest.mark.gpu
def test_fp8_engine_from_observed_scales(tmp_path):
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    from families.xlstm.network import build_plan, input_names

    config = write_checkpoint(tmp_path)
    sequences = [[0, 5, 17, 99, 3, 64], [0, 9, 9, 120, 33]]
    observed = build_plan(tmp_path, config, False, precision="bf16", observe=True)
    amax = quantization.observe(observed, config, sequences, trt.Logger(trt.Logger.WARNING))
    assert set(amax) == set(input_names(config))
    assert all(np.isfinite(value) and value > 0 for value in amax.values())
    scales = quantization.select_input_scales(amax, config)
    assert set(scales) == set(amax)

    ids = [0, 5, 17, 99, 3, 64, 64, 8]
    reference = run_plan(build_plan(tmp_path, config, False, precision="bf16"), config, ids)

    def error(input_scales):
        plan = build_plan(tmp_path, config, False, precision="bf16", input_scales=input_scales)
        logits = run_plan(plan, config, ids)
        assert torch.isfinite(logits).all()
        return float((logits - reference).abs().mean() / reference.abs().mean())

    calibrated = error(scales)
    broken = error({name: quantization.InputScale(s.amax * 0.1) for name, s in scales.items()})
    assert 0 < calibrated < 0.1, calibrated
    assert broken > 2 * calibrated, (calibrated, broken)
