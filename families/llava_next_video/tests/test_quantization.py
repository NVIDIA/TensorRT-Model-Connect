# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LLaVA-NeXT-Video decoder: recipe, scales, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.llava_next_video import calibrate_scales, quantization
from families.llava_next_video.model import build
from families.llava_next_video.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
    scale_name,
    text_quantization,
)
from families.llava_next_video.tests.test_build import run_tiny
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "llava_next_video-h4096-l32-i11008"
TEXT = {"hidden_size": 4096, "num_hidden_layers": 32, "intermediate_size": 11008}
STEMS = tuple(stem for _, stem in PROJECTIONS)
# The down projections of layers 1 and 30 see the massive activations (42x and 109x the median).
OUTLIERS = ["layer.1.w_down", "layer.30.w_down"]


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_nonfinite_weights_are_rejected():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(TEXT)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(32) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    assert sorted(name for name, value in entry.items() if value is None) == OUTLIERS


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_o"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None and kept["layer.2.w_o"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_projection_names_match_the_checkpoint_and_calibration_layouts():
    assert scale_name("model.language_model.layers.3.mlp.down_proj") == "layer.3.w_down"
    assert scale_name("model.language_model.layers.12.self_attn.o_proj") == "layer.12.w_o"
    for name in (
        "model.vision_tower.encoder.layers.3.mlp.fc1",
        "model.vision_tower.encoder.layers.3.self_attn.q_proj",
        "model.multi_modal_projector.linear_1",
        "lm_head",
    ):
        assert scale_name(name) is None
        assert calibrate_scales.projection_name(name) is None
    for name in (
        "language_model.model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name) == "layer.3.w_down"
    assert calibrate_scales.projection_name("model.language_model.layers.3.mlp.up_proj.x") is None


def test_recipe_quantizes_every_projection_except_the_outliers():
    recipe = text_quantization(TEXT, _norm(), "fp8")
    assert len(recipe.input_scales) == 7 * 32 - len(OUTLIERS)
    for name, value in recipe.input_scales.items():
        assert SCALES[KEY]["scales"][scale_name(name)] == value
    for stem in STEMS:
        kind_scales = [
            value for name, value in recipe.input_scales.items() if scale_name(name).endswith(stem)
        ]
        assert max(kind_scales) < 20 * statistics.median(kind_scales)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_up"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_up": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": float("nan")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: entry)
        with pytest.raises(ValueError, match=error):
            text_quantization(TEXT, _norm(), "fp8")


def test_other_configs_other_checkpoints_and_other_formats_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        text_quantization({**TEXT, "num_hidden_layers": 40}, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        text_quantization(TEXT, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            text_quantization(TEXT, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Options:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    options = Options()
    QuantContext({}).configure(options)
    assert options.build_route == route
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization"),
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "fp32"}, "precision fp16"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "llava_next_video",
            "task": "video_text_to_text",
            "precision": "fp16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


@pytest.mark.gpu
def test_tiny_fp8_text_engine_has_fp8_weights_and_tracks_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.llava_next_video.tests.math_check import tiny_model

    c, m = tiny_model()
    weights = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    text = c.text_config.to_dict()
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(3) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: scales)
    recipe = text_quantization(text, weights["model.language_model.norm.weight"], "fp8")
    assert len(recipe.input_scales) == 20
    reference, info = run_tiny(c, weights, "text", half=True)
    assert "fp8" not in info
    actual, info = run_tiny(c, weights, "text", half=True, quant=recipe)
    assert "fp8" in info
    expected, logits = reference["logits"].reshape(-1), actual["logits"].reshape(-1)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=0)
    assert cosine > 0.98, float(cosine)
