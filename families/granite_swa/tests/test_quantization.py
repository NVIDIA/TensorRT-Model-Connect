# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Granite SWA backbone: recipe, scales, rejected inputs, engines."""

from dataclasses import replace
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.granite_swa import calibrate_scales, quantization
from families.granite_swa.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    backbone_quantization,
    final_norm_head,
    quantize_fp8_weight,
    quantized_tensors,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "granite_swa-h2560-l24-i8192"
GRANITE = {"hidden_size": 2560, "num_hidden_layers": 24, "intermediate_size": 8192}
# The down projection of the last layer sees inputs above 20x the median of its kind.
OUTLIERS = ["layers.23.mlp.down_proj"]


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(2560, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(GRANITE)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layers.{layer}.{name}" for layer in range(24) for name in PROJECTIONS}
    assert [name for name, value in entry.items() if value is None] == OUTLIERS
    for projection in PROJECTIONS:
        kind = [v for name, v in entry.items() if name.endswith(projection) and v is not None]
        assert all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layers.{layer}.{name}": 1.0 for layer in range(4) for name in PROJECTIONS}
    scales["layers.3.mlp.down_proj"] = 21.0
    scales["layers.2.mlp.up_proj"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layers.3.mlp.down_proj"] is None
    assert kept["layers.2.mlp.up_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names():
    assert calibrate_scales.scale_name("model.layers.3.mlp.down_proj") == "layers.3.mlp.down_proj"
    assert calibrate_scales.scale_name("model.layers.12.mlp.gate_proj") == "layers.12.mlp.gate_proj"
    for name in (
        "model.layers.12.self_attn.q_proj",
        "model.layers.12.self_attn.o_proj",
        "model.layers.3.mlp",
        "model.layers.3.mlp.up_proj.weight",
        "lm_head",
        "model.embed_tokens",
    ):
        assert calibrate_scales.scale_name(name) is None


def test_fp8_recipe_quantizes_every_mlp_projection_except_the_outliers():
    recipe = backbone_quantization(GRANITE, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(expected) == 3 * 24 - len(OUTLIERS)
    assert not any(recipe.quantized(f"layers.0.self_attn.{name}") for name in "qkvo")


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    name = "layers.3.mlp.up_proj"
    for broken, error in (
        (lambda entry: entry.pop(name), "no entry"),
        (lambda entry: entry.update({name: 0.0}), "positive"),
        (lambda entry: entry.update({name: float("inf")}), "positive"),
        (lambda entry: entry.update({name: True}), "positive"),
        (lambda entry: entry.update({name: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            backbone_quantization(GRANITE, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        backbone_quantization(dict(GRANITE, num_hidden_layers=16), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        backbone_quantization(GRANITE, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            backbone_quantization(GRANITE, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "change",
    [
        {"quantization": "int8"},
        {"quantization": "nvfp4"},
        {"quantization": "fp8", "precision": "fp32"},
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change):
    from families.granite_swa.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        tmp_path, tmp_path / "x.bundle", "granite_swa", "text_to_token_features", "bf16"
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


def test_quantized_checkpoint_tensors_are_listed():
    torch = pytest.importorskip("torch")

    tensors = {
        "model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.ones(4, 4, dtype=torch.bfloat16),
    }
    assert quantized_tensors(tensors) == []
    tensors["model.layers.0.mlp.up_proj.weight_scale"] = torch.ones(1)
    tensors["model.layers.0.mlp.gate_proj.weight"] = torch.ones(4, 4).to(torch.float8_e4m3fn)
    assert quantized_tensors(tensors) == [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight_scale",
    ]


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_gemms_and_tracks_bf16(tmp_path):
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.granite_swa.model import build_engine

    from .test_model import _run, _tiny_config, _tiny_weights

    cfg = _tiny_config(tmp_path)
    weights = _tiny_weights(cfg)
    scales = {f"layers.{layer}.{name}": 0.05 for layer in range(3) for name in PROJECTIONS}
    recipe = QuantContext(scales)
    ids = [5, 17, 96, 0, 42, 42, 8, 63, 1, 30]
    half = _run(build_engine(weights, cfg, precision="bf16"), ids)
    plan = build_engine(weights, cfg, precision="bf16", quant=recipe)
    quantized = _run(plan, ids)
    assert np.isfinite(quantized).all()
    cosine = (half * quantized).sum(-1) / (
        np.linalg.norm(half, axis=-1) * np.linalg.norm(quantized, axis=-1)
    )
    assert cosine.min() > 0.98, cosine
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = (
        engine.create_engine_inspector()
        .get_engine_information(trt.LayerInformationFormat.JSON)
        .lower()
    )
    assert "fp8" in info or "e4m3" in info
