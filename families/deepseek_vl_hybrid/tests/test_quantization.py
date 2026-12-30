# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the DeepSeek-VL Hybrid decoder: recipe, scales, rejected inputs."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.deepseek_vl_hybrid import calibrate_scales, quantization
from families.deepseek_vl_hybrid.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    SCALE_KEY,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    projection_names,
    quantize_fp8_weight,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
LANGUAGE = "model.language_model."


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float16)
    norm[:8] = SCALES[SCALE_KEY]["final_norm_head"] if head is None else head
    return norm


def _restore(packed, scale):
    import torch

    return torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float16)
    packed, scale = quantize_fp8_weight(weight)
    reference = weight.astype(np.float32)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(reference).max()) / 448)
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(_restore(packed, scale), reference, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = _restore(packed, scale)
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_decoder_projection_of_the_published_model():
    assert list(SCALES) == [SCALE_KEY] == ["deepseek_vl_hybrid-h4096-l30-i11008"]
    head = SCALES[SCALE_KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float16(value)) == value for value in head)
    entry = SCALES[SCALE_KEY]["scales"]
    assert set(entry) == set(projection_names()) and len(entry) == 7 * 30
    for stem in PROJECTIONS:
        kind = [
            value
            for name, value in entry.items()
            if name.endswith("." + stem) and value is not None
        ]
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
        "model.high_res_vision_model.vision_encoder.layers.3.attn.qkv",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "model.language_model.layers.3.mlp",
        "model.aligner.proj",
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
    recipe = decoder_quantization(_norm(), "fp8")
    entry = SCALES[SCALE_KEY]["scales"]
    expected = {name: value for name, value in entry.items() if value is not None}
    assert recipe.input_scales == expected
    assert len(recipe.input_scales) == 7 * 30 - sum(value is None for value in entry.values())
    assert recipe.quantized(LANGUAGE + "layers.0.self_attn.q_proj")
    for other in ("lm_head", "model.aligner.proj", "layers.0.self_attn.q_proj"):
        assert not recipe.quantized(other)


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
        entry = dict(SCALES[SCALE_KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(_norm(), "fp8")
    entry = dict(SCALES[SCALE_KEY]["scales"], **{"layers.3.mlp.up_proj": None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda norm: entry)
    assert "layers.3.mlp.up_proj" not in decoder_quantization(_norm(), "fp8").input_scales


def test_other_checkpoints_and_quantizations_are_rejected():
    head = list(SCALES[SCALE_KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[SCALE_KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(_norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(_norm(), unsupported)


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
    from families.deepseek_vl_hybrid.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="deepseek_vl_hybrid",
        task="images_text_to_text",
        precision="fp16",
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match="quantization must be none or fp8"):
        build(request, object())


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_projection_has_fp8_weights_and_tracks_the_bf16_projection():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.deepseek_vl_hybrid.graph import Graph, create_network, serialize

    name = LANGUAGE + "layers.0.mlp.up_proj"
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((128, 64)) / 8).astype(np.float16)
    rows = rng.standard_normal((5, 64)).astype(np.float32)
    recipe = QuantContext({"layers.0.mlp.up_proj": float(np.abs(rows).max()) / 448})
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    outputs = {}
    for label, quant in (("bf16", None), ("fp8", recipe)):
        logger, builder, net, settings = create_network()
        if quant is not None:
            quant.configure(settings)
        graph = Graph(net, {name + ".weight": weight}, quant)
        value = net.add_input("value", trt.float32, (5, 64))
        graph.mark(graph.linear(value, name), "projection")
        engine = runtime.deserialize_cuda_engine(
            serialize(builder, net, settings, None, graph.buffers)
        )
        context = engine.create_execution_context()
        tensors = {
            "value": torch.tensor(rows, device="cuda"),
            "projection": torch.empty((5, 128), device="cuda"),
        }
        for key, tensor in tensors.items():
            assert context.set_tensor_address(key, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (label == "fp8"), label
        outputs[label] = tensors["projection"].reshape(-1)
    assert torch.isfinite(outputs["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["fp8"], outputs["bf16"], dim=0)
    assert cosine > 0.99, float(cosine)
