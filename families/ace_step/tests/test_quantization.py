# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACE-Step FP8: weight scaling, recipe coverage, scale table, calibration tool, engine."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt")

from families.ace_step import calibrate_fp8_scales, quantization  # noqa: E402
from families.ace_step.model import _DIT_CONFIG  # noqa: E402
from families.ace_step.quantization import (  # noqa: E402
    BF16_LAYERS,
    MODEL_KEY,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    flow_fp8_scales,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
)

_DATA = Path(__file__).parent / "data"


def test_model_key_matches_the_validated_dit_config():
    config = _DIT_CONFIG
    expected = (
        f"acestep-v15-xl-turbo-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}"
    )
    assert MODEL_KEY == expected
    assert quantization.LAYERS == config["num_hidden_layers"]


def test_fp8_weight_scale_is_amax_over_448():
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor_and_rejects_nan():
    packed, scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR
    assert np.all(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) == 0)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.full((2, 2), np.nan, np.float32))


def test_recipe_is_the_dit_mlp_without_the_edge_layers():
    names = projection_names()
    assert len(names) == (32 - len(BF16_LAYERS)) * len(PROJECTIONS) == len(set(names))
    assert BF16_LAYERS == (0, 1, 30, 31)
    layers = {int(name.split(".")[1]) for name in names}
    assert layers == set(range(2, 30))
    assert all(name.startswith("layers.") and ".mlp." in name for name in names)


def test_committed_scales_match_the_recipe():
    scales = load_activation_scales()
    assert set(scales) == set(projection_names())
    quantized = flow_fp8_scales("fp8")
    assert quantized and set(quantized) <= set(scales)
    assert all(np.isfinite(value) and value > 0 for value in quantized.values())
    assert {name for name, value in scales.items() if value is None} == set(scales) - set(quantized)


def _write(tmp_path, table) -> Path:
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    return path


def test_missing_stale_or_invalid_scales_raise(tmp_path):
    with pytest.raises(RuntimeError, match="requires"):
        load_activation_scales(tmp_path / "absent.json")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales(_write(tmp_path, {"other-model": {}}))
    full = {name: 0.05 for name in projection_names()}
    stale = dict(full)
    stale.pop(projection_names()[0])
    with pytest.raises(ValueError, match="does not match the recipe"):
        load_activation_scales(_write(tmp_path, {MODEL_KEY: stale}))
    for bad in (0.0, -1.0, float("inf"), "0.1", True):
        broken = {**full, projection_names()[3]: bad}
        with pytest.raises(ValueError, match="finite and positive"):
            load_activation_scales(_write(tmp_path, {MODEL_KEY: broken}))
    with_null = {**full, projection_names()[5]: None}
    assert (
        load_activation_scales(_write(tmp_path, {MODEL_KEY: with_null}))[projection_names()[5]]
        is None
    )


def test_quantization_option():
    assert flow_fp8_scales(None) == {} == flow_fp8_scales("none")
    for unsupported in ("nvfp4", "int8", "FP8"):
        with pytest.raises(ValueError, match="none or fp8"):
            flow_fp8_scales(unsupported)


def test_all_null_table_is_an_error(monkeypatch):
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda: dict.fromkeys(projection_names())
    )
    with pytest.raises(RuntimeError, match="no projection"):
        flow_fp8_scales("fp8")


def test_build_rejects_unknown_quantization_before_reading_the_checkpoint():
    from types import SimpleNamespace

    from families.ace_step.model import build

    request = SimpleNamespace(
        task="text_to_audio",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_sequence_length=256,
        quantization="int8",
        fp32_layers=None,
    )
    with pytest.raises(ValueError, match="fp8 or none"):
        build(request, None)


def test_calibration_tool_marks_outliers_and_keeps_test_prompts_out():
    names = projection_names()
    scales = {name: 0.01 for name in names}
    scales[names[0]] = 0.21  # 21x the median of its kind
    scales[names[1]] = 0.19
    filtered = calibrate_fp8_scales.outlier_filtered(scales)
    assert filtered[names[0]] is None and filtered[names[1]] == 0.19
    prompts = {path.read_text(encoding="utf-8").strip() for path in _DATA.glob("*.txt")}
    assert prompts and not prompts & set(calibrate_fp8_scales.CAPTIONS)
    # Calibration seeds do not include the test seed 42.
    assert calibrate_fp8_scales.CALIBRATION_SEED > 42


def test_calibration_tool_cli_merges_into_the_table(monkeypatch, tmp_path):
    output = _write(tmp_path, {"other-model": {"x": 1.0}})
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda checkpoint: {"layers.2.mlp.up_proj": 0.5}
    )
    calibrate_fp8_scales.main([str(tmp_path), "--output", str(output)])
    table = json.loads(output.read_text(encoding="utf-8"))
    assert table == {"other-model": {"x": 1.0}, MODEL_KEY: {"layers.2.mlp.up_proj": 0.5}}


@pytest.mark.gpu
@pytest.mark.parametrize("input_dtype", ["bf16", "fp32"])
def test_fp8_projection_builds_and_matches(input_dtype):
    import torch

    from families.ace_step.graph import BF16, FP32, Graph

    from .test_precision import _run

    rng = np.random.default_rng(0)
    weight = rng.normal(0.0, 0.05, (64, 128)).astype(np.float32)
    x = rng.normal(0.0, 1.0, (1, 8, 128)).astype(np.float32)
    weights = {"proj.weight": weight.astype(ml_dtypes.bfloat16)}
    reference = x @ weight.astype(ml_dtypes.bfloat16).astype(np.float32).T

    def build(scale):
        g = Graph(weights, False, {"proj": scale})
        inp = g.net.add_input("in", FP32, (1, 8, 128))
        source = g.cast(inp, BF16) if input_dtype == "bf16" else inp
        return _run(g, g.linear(source, "proj"), torch.from_numpy(x).cuda())

    good = build(float(np.abs(x).max()) / 448.0)
    error = np.linalg.norm(good - reference) / np.linalg.norm(reference)
    assert error < 0.06
    # A scale 10x too small clips the activations: the result is clearly wrong.
    clipped = build(float(np.abs(x).max()) / 4480.0)
    assert np.linalg.norm(clipped - reference) / np.linalg.norm(reference) > 0.3
    with pytest.raises(ValueError, match="must not have a bias"):
        g = Graph({**weights, "proj.bias": np.zeros(64, ml_dtypes.bfloat16)}, False, {"proj": 0.1})
        g.linear(g.net.add_input("in", BF16, (1, 8, 128)), "proj", bias=True)
