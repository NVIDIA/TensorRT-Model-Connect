# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 recipe, scale file and weight quantization of the Ling3 hybrid decoder."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from families.bailing_hybrid import calibrate_fp8_scales, quantization
from families.bailing_hybrid.model import build

CFG = {
    "hidden_size": 1536,
    "num_hidden_layers": 24,
    "num_experts": 128,
    "moe_intermediate_size": 512,
    "layer_group_size": 4,
    "first_k_dense_replace": 1,
}


def _norm():
    return np.linspace(0.5, 1.5, 1536, dtype=np.float32)


def _table(path, scales, norm=None):
    entry = {
        "final_norm_head": quantization.final_norm_head(_norm() if norm is None else norm),
        "scales": scales,
    }
    path.write_text(json.dumps({quantization.scale_key(CFG): entry}), encoding="utf-8")
    return path


def test_recipe_is_the_routed_experts_of_every_moe_layer():
    names = quantization.quantized_names(CFG)
    assert len(names) == len(set(names)) == 2 * 23
    assert "model.layers.0.mlp.experts.gate_up" not in names
    assert names[:2] == ["model.layers.1.mlp.experts.gate_up", "model.layers.1.mlp.experts.down"]
    assert names[-1] == "model.layers.23.mlp.experts.down"


def test_committed_scales_cover_the_recipe():
    path = quantization.Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    entry = json.loads(path.read_text(encoding="utf-8"))[quantization.scale_key(CFG)]
    assert sorted(entry["scales"]) == sorted(quantization.quantized_names(CFG))
    assert len(entry["final_norm_head"]) == quantization.IDENTITY_VALUES


def test_load_scales_drops_null_and_checks_the_checkpoint(tmp_path):
    names = quantization.quantized_names(CFG)
    scales = {name: 0.01 for name in names}
    scales[names[0]] = None
    path = _table(tmp_path / "scales.json", scales)
    loaded = quantization.load_activation_scales(CFG, _norm(), path)
    assert names[0] not in loaded and len(loaded) == len(names) - 1
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.load_activation_scales(CFG, _norm() * 2, path)
    with pytest.raises(NotImplementedError, match="no calibrated"):
        quantization.load_activation_scales(dict(CFG, hidden_size=1024), _norm(), path)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), True])
def test_load_scales_rejects_invalid_values(tmp_path, bad):
    scales = {name: 0.01 for name in quantization.quantized_names(CFG)}
    scales["model.layers.1.mlp.experts.down"] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.load_activation_scales(CFG, _norm(), _table(tmp_path / "s.json", scales))


def test_load_scales_rejects_a_missing_projection(tmp_path):
    scales = {name: 0.01 for name in quantization.quantized_names(CFG)[1:]}
    with pytest.raises(ValueError, match="no entry"):
        quantization.load_activation_scales(CFG, _norm(), _table(tmp_path / "s.json", scales))


def test_outliers_stay_unquantized():
    scales = {f"model.layers.{i}.mlp.experts.down": 0.01 for i in range(1, 6)}
    scales["model.layers.9.mlp.experts.down"] = 0.5
    scales["model.layers.1.mlp.experts.gate_up"] = 0.5
    result = quantization.outlier_scales(scales)
    assert result["model.layers.9.mlp.experts.down"] is None
    assert result["model.layers.1.mlp.experts.gate_up"] == 0.5
    assert result["model.layers.1.mlp.experts.down"] == 0.01


def test_expert_grid_holds_exact_e4m3_values():
    stack = np.random.default_rng(0).standard_normal((4, 8, 16)).astype(np.float32)
    grid, scale = quantization.quantize_fp8_grid(stack)
    assert grid.dtype == np.float16 and grid.shape == stack.shape
    as_fp8 = torch.from_numpy(grid).to(torch.float8_e4m3fn).to(torch.float16)
    assert torch.equal(as_fp8, torch.from_numpy(grid))
    assert np.abs(grid).max() == 448
    assert scale == pytest.approx(np.abs(stack).max() / 448)


def test_expert_grid_floor_and_nonfinite_weights():
    assert quantization.quantize_fp8_grid(np.zeros((2, 4, 4)))[1] == quantization.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        quantization.quantize_fp8_grid(np.array([[[1.0, np.inf]]]))


def test_quantized_checkpoint_is_refused():
    weights = SimpleNamespace(index={"model.layers.1.attention.q_proj.weight_scale_inv": "a"})
    with pytest.raises(ValueError, match="already quantized"):
        quantization.fp8_context(CFG, weights)


def test_unknown_quantization_is_refused():
    request = SimpleNamespace(
        task="text_continuation", backend="trt", dynamic_kv_cache=False, quantization="nvfp4"
    )
    with pytest.raises(NotImplementedError, match="none or fp8"):
        build(request, None)


@pytest.mark.parametrize(
    "module,expected",
    [
        ("model.layers.1.mlp.experts.7.gate_proj", ("model.layers.1.mlp.experts.gate_up", 7)),
        ("model.layers.1.mlp.experts.7.up_proj", ("model.layers.1.mlp.experts.gate_up", 7)),
        ("model.layers.2.mlp.experts.0.down_proj", ("model.layers.2.mlp.experts.down", 0)),
        ("model.layers.2.mlp.shared_experts.down_proj", None),
        ("model.layers.0.mlp.down_proj", None),
        ("model.layers.4.attention.f_proj", None),
    ],
)
def test_calibration_names(module, expected):
    assert calibrate_fp8_scales.scale_name(module) == expected


def test_calibration_cli_and_sample_lengths(monkeypatch):
    assert calibrate_fp8_scales.token_limit(7) == 1024
    assert calibrate_fp8_scales.token_limit(0) == 512
    monkeypatch.setattr("sys.argv", ["calibrate_fp8_scales"])
    with pytest.raises(SystemExit):
        calibrate_fp8_scales.main()
