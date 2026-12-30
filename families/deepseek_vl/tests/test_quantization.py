# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the DeepSeek-VL decoder: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.deepseek_vl import calibrate_scales, quantization
from families.deepseek_vl.config import Config
from families.deepseek_vl.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "deepseek_vl-h2048-l24-i5632"
TEXT = {"hidden_size": 2048, "num_hidden_layers": 24, "intermediate_size": 5632}


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(2048, np.float16)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float16)
    packed, scale = quantize_fp8_weight(weight)
    reference = weight.astype(np.float32)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(reference).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, reference, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_decoder_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(TEXT)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float16(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(TEXT)) and len(entry) == 7 * 24
    assert sorted(name for name, value in entry.items() if value is None) == [
        "layers.1.mlp.down_proj", "layers.23.mlp.down_proj",
    ]
    for stem in PROJECTIONS:
        kind = [value for name, value in entry.items() if name.endswith("." + stem) and value is not None]
        assert all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layers.{layer}.{stem}": 1.0 for layer in range(4) for stem in PROJECTIONS}
    scales["layers.3.mlp.down_proj"] = 21.0
    scales["layers.2.self_attn.q_proj"] = 19.0
    kept = calibrate_scales.mark_outliers(scales)
    assert kept["layers.3.mlp.down_proj"] is None
    assert kept["layers.2.self_attn.q_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_and_images(tmp_path):
    name = calibrate_scales.scale_name
    assert name("model.language_model.layers.3.mlp.down_proj") == "layers.3.mlp.down_proj"
    assert name("model.language_model.layers.12.self_attn.o_proj") == "layers.12.self_attn.o_proj"
    for other in (
        "model.vision_model.vision_model.encoder.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "model.language_model.layers.3.mlp",
        "model.aligner.linear1",
        "lm_head",
    ):
        assert name(other) is None
    for index in range(3):
        (tmp_path / f"{index}.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("")
    assert [p.name for p in calibrate_scales.image_files(tmp_path, 2, 1)] == ["1.jpg", "2.jpg"]
    with pytest.raises(ValueError, match="fewer"):
        calibrate_scales.image_files(tmp_path, 3, 1)
    with pytest.raises(SystemExit):
        calibrate_scales.main(["--help"])


def test_fp8_recipe_quantizes_every_decoder_projection_except_outliers():
    recipe = decoder_quantization(TEXT, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(recipe.input_scales) == 7 * 24 - 2
    assert not any(name.startswith(("encoder.", "aligner.", "lm_head")) for name in recipe.input_scales)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layers.3.mlp.up_proj"), "no entry"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": 0.0}), "positive"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": -1.0}), "positive"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": float("nan")}), "positive"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": float("inf")}), "positive"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": True}), "positive"),
        (lambda entry: entry.update({"layers.3.mlp.up_proj": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(TEXT, _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{"layers.3.mlp.up_proj": None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
    assert "layers.3.mlp.up_proj" not in decoder_quantization(TEXT, _norm(), "fp8").input_scales


def test_other_configs_and_other_checkpoints_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(dict(TEXT, num_hidden_layers=12), _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(TEXT, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(TEXT, _norm(), unsupported)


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


@pytest.mark.parametrize("quantization_name", ["int8", "nvfp4", "fp4"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization_name):
    from families.deepseek_vl.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path, output_path=tmp_path / "x.bundle", family="deepseek_vl",
        task="images_text_to_text", precision="fp16", quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization must be none or fp8"):
        build(request, object())


def _tiny():
    text = {
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "head_dim": 16, "vocab_size": 256, "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
    }
    config = Config(text=text, vision={"image_size": 32, "patch_size": 16}, image_token_id=7)
    rng = np.random.default_rng(0)
    weights = {"norm.weight": np.ones(64, np.float16),
               "lm_head.weight": (rng.standard_normal((256, 64)) / 8).astype(np.float16)}
    for layer in range(2):
        prefix = f"layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + norm + ".weight"] = np.ones(64, np.float16)
        for name, shape in (("self_attn.q_proj", (64, 64)), ("self_attn.k_proj", (64, 64)),
                            ("self_attn.v_proj", (64, 64)), ("self_attn.o_proj", (64, 64)),
                            ("mlp.gate_proj", (128, 64)), ("mlp.up_proj", (128, 64)),
                            ("mlp.down_proj", (64, 128))):
            weights[prefix + name + ".weight"] = (rng.standard_normal(shape) / np.sqrt(shape[1])).astype(np.float16)
    return config, weights


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_the_unquantized_decoder(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.deepseek_vl.graph import build_decoder_engine

    config, weights = _tiny()
    scales = {name: 0.02 for name in projection_names(config.text)}
    scales["layers.1.mlp.down_proj"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: scales)
    recipe = decoder_quantization(config.text, weights["norm.weight"], "fp8")
    assert len(recipe.input_scales) == 13
    rows, capacity = 3, 16
    rng = np.random.default_rng(1)
    mask = torch.zeros(rows, rows, device="cuda")
    mask[torch.triu(torch.ones(rows, rows, dtype=torch.bool, device="cuda"), 1)] = -1.0e30
    inputs = {
        "inputs_embeds": torch.tensor(rng.standard_normal((rows, 64)), dtype=torch.float32, device="cuda"),
        "position_ids": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": mask,
        "past_key": torch.zeros(2, 4, 0, 16, device="cuda"),
        "past_value": torch.zeros(2, 4, 0, 16, device="cuda"),
    }
    placeholder = torch.zeros(1, device="cuda")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        engine = runtime.deserialize_cuda_engine(build_decoder_engine(config, weights, capacity, quant_ctx=quant))
        context = engine.create_execution_context()
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            # The empty past still needs a valid address.
            context.set_tensor_address(key, (tensor if tensor.numel() else placeholder).data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                assert engine.get_tensor_dtype(key) == trt.float32
                outputs[key] = torch.empty(tuple(context.get_tensor_shape(key)), device="cuda")
                context.set_tensor_address(key, outputs[key].data_ptr())
        stream = torch.cuda.current_stream()
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        assert tuple(outputs["present_key"].shape) == (2, 4, rows, 16)
        info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON).lower()
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = outputs["logits"].reshape(-1)
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)
