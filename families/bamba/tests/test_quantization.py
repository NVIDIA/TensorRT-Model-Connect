# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Bamba decoder: recipe, scales, rejected inputs, tiny engines."""

from dataclasses import replace
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.bamba import calibrate_scales, quantization
from families.bamba.quantization import (
    ACTIVATION_SCALES_FILENAME,
    ATTENTION_PROJECTIONS,
    FEED_FORWARD_PROJECTIONS,
    MAMBA_PROJECTIONS,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "bamba-h4096-l32-i14336"
CFG = {"hidden_size": 4096, "num_hidden_layers": 32, "intermediate_size": 14336,
       "attn_layer_indices": [9, 18, 27]}
OUTLIERS = [
    "layers.18.feed_forward.down_proj", "layers.26.feed_forward.down_proj",
    "layers.27.feed_forward.down_proj", "layers.29.feed_forward.down_proj",
    "layers.30.feed_forward.down_proj", "layers.31.feed_forward.down_proj",
    "layers.8.mamba.out_proj",
]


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
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_projection_names_follow_the_hybrid_layer_order():
    names = projection_names(CFG)
    assert len(names) == 29 * 2 + 3 * 4 + 32 * 3
    assert "layers.9.self_attn.o_proj" in names and "layers.9.mamba.in_proj" not in names
    assert "layers.8.mamba.out_proj" in names and "layers.8.self_attn.q_proj" not in names
    assert len(projection_names(CFG, RECIPE)) == 29 * 2 + 32 * 3


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(CFG)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(CFG))
    assert sorted(name for name, value in entry.items() if value is None) == sorted(OUTLIERS)
    for stem in MAMBA_PROJECTIONS + ATTENTION_PROJECTIONS + FEED_FORWARD_PROJECTIONS:
        kind = [value for name, value in entry.items() if name.endswith("." + stem) and value is not None]
        assert kind and all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_and_calibration_names():
    scales = {f"layers.{layer}.{stem}": 1.0 for layer in range(4) for stem in RECIPE}
    scales["layers.3.feed_forward.down_proj"] = 21.0
    scales["layers.2.mamba.in_proj"] = 19.0
    kept = calibrate_scales.mark_outliers(scales)
    assert kept["layers.3.feed_forward.down_proj"] is None
    assert kept["layers.2.mamba.in_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1
    name = calibrate_scales.scale_name
    assert name("model.layers.3.mamba.in_proj") == "layers.3.mamba.in_proj"
    assert name("model.layers.9.self_attn.k_proj") == "layers.9.self_attn.k_proj"
    assert name("model.layers.0.feed_forward.down_proj") == "layers.0.feed_forward.down_proj"
    for other in ("model.layers.3.mamba.conv1d", "model.layers.3.mamba", "lm_head", "model.embed_tokens",
                  "model.layers.3.mamba.in_proj.input_quantizer"):
        assert name(other) is None
    assert calibrate_scales.sample_text({"text": "plain"}) == "plain"
    assert calibrate_scales.sample_text({"messages": [{"content": "a"}, {"content": "b"}]}) == "a\nb"
    assert calibrate_scales.windows([list(range(300)), [1, 2]], 64, 10) == [
        list(range(64)), list(range(256, 300)), [1, 2],
    ]
    assert len(calibrate_scales.windows([list(range(1000))], 64, 2)) == 2
    with pytest.raises(SystemExit):
        calibrate_scales.main(["--help"])


def test_fp8_recipe_quantizes_mamba_and_feed_forward_projections_only():
    recipe = decoder_quantization(CFG, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items()
                if value is not None and ".self_attn." not in name}
    assert recipe.input_scales == expected
    assert len(recipe.input_scales) == 29 * 2 + 32 * 3 - len(OUTLIERS)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    target = "layers.3.feed_forward.up_proj"
    for broken, error in (
        (lambda entry: entry.pop(target), "no entry"),
        (lambda entry: entry.update({target: 0.0}), "positive"),
        (lambda entry: entry.update({target: -1.0}), "positive"),
        (lambda entry: entry.update({target: float("nan")}), "positive"),
        (lambda entry: entry.update({target: float("inf")}), "positive"),
        (lambda entry: entry.update({target: True}), "positive"),
        (lambda entry: entry.update({target: "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(CFG, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{target: None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    assert target not in decoder_quantization(CFG, _norm(), "fp8").input_scales


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(dict(CFG, num_hidden_layers=16), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(CFG, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(CFG, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Settings:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    settings = Settings()
    QuantContext({}).configure(settings)
    assert settings.build_route == route
    assert settings.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "changes", [{"quantization": "nvfp4"}, {"quantization": "int8"}, {"quantization": "fp8", "precision": "bf16"}]
)
def test_unsupported_quantized_requests_fail_before_loading(tmp_path, changes):
    from families.bamba.model import build

    request = BuildRequest(tmp_path, tmp_path / "model.bundle", "bamba", "text_to_token_features", "fp32")
    with pytest.raises(NotImplementedError, match="fp8"):
        build(replace(request, **changes), None)


def _tiny():
    import torch
    from transformers import BambaConfig, BambaModel

    with torch.random.fork_rng():
        torch.manual_seed(7)
        config = BambaConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=32, max_position_embeddings=64, attn_rotary_emb=8,
            attn_layer_indices=[1], mamba_d_state=16, mamba_d_conv=4, mamba_d_head=16, mamba_n_heads=8,
            mamba_n_groups=1, mamba_expand=2, rms_norm_eps=1e-5,
        )
        model = BambaModel(config).eval()
    weights = {name: value.float().numpy() for name, value in model.state_dict().items()}
    raw = config.to_dict()
    raw["architectures"] = ["BambaForCausalLM"]
    raw.pop("rope_parameters", None)
    return raw, weights


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_weights_and_tracks_fp32(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.bamba.model import build_engine, resolve

    raw, weights = _tiny()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = resolve(tmp_path, 16)
    scales = {name: 0.02 for name in projection_names(cfg)}
    scales["layers.2.feed_forward.down_proj"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda c, norm: scales)
    recipe = decoder_quantization(cfg, weights["final_layernorm.weight"], "fp8")
    assert len(recipe.input_scales) == 2 * 2 + 3 * 3 - 1
    ids = torch.tensor([[5, 17, 0, 3, 9, 30, 2]], dtype=torch.int32, device="cuda")
    positions = torch.arange(ids.shape[1], dtype=torch.int32, device="cuda")[None]
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    features = {}
    for name, quant in (("fp32", None), ("fp8", recipe)):
        engine = runtime.deserialize_cuda_engine(build_engine(weights, cfg, quant_ctx=quant))
        context = engine.create_execution_context()
        for key, tensor in (("input_ids", ids), ("position_ids", positions)):
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
        output = torch.empty((1, ids.shape[1], 64), device="cuda")
        context.set_tensor_address("last_hidden_state", output.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON).lower()
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        features[name] = output[0]
    assert torch.isfinite(features["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(features["fp8"], features["fp32"], dim=-1)
    assert float(cosine.min()) > 0.98, cosine.tolist()
