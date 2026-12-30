# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Granite Vision 4.1 decoder: recipe, scales, rejected inputs."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.granite4_vision import calibrate_scales, quantization
from families.granite4_vision.quantization import (
    ACTIVATION_SCALES_FILENAME,
    LANGUAGE,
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
KEY = "granite4_vision-h2560-l40-i8192"
# Inputs far above the other down projections in the published checkpoint.
OUTLIERS = {"layers.6.mlp.down_proj", "layers.39.mlp.down_proj"}


def _config(layers=40):
    return {"hidden_size": 2560, "num_hidden_layers": layers, "intermediate_size": 8192}


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(2560, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def _restore(packed, scale):
    import torch

    return torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(_restore(packed, scale), weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = _restore(packed, scale)
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert scale_key(_config()) == KEY and list(SCALES) == [KEY]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(np.isfinite(head))
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(40)) and len(entry) == 40 * 7
    assert {name for name, value in entry.items() if value is None} == OUTLIERS
    for stem in PROJECTIONS:
        kind = [
            value
            for name, value in entry.items()
            if name.endswith("." + stem) and value is not None
        ]
        assert kind and all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layers.{layer}.{stem}": 1.0 for layer in range(4) for stem in PROJECTIONS}
    scales["layers.3.mlp.down_proj"] = 21.0
    scales["layers.2.self_attn.q_proj"] = 19.0
    kept = calibrate_scales.mark_outliers(scales)
    assert kept["layers.3.mlp.down_proj"] is None
    assert kept["layers.2.self_attn.q_proj"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_images_and_cli(tmp_path):
    name = calibrate_scales.scale_name
    assert name(LANGUAGE + "layers.3.mlp.up_proj") == "layers.3.mlp.up_proj"
    assert name(LANGUAGE + "layers.12.self_attn.o_proj") == "layers.12.self_attn.o_proj"
    for other in (
        LANGUAGE + "layers.3.mlp.up_proj.input_quantizer",
        LANGUAGE + "layers.3.mlp",
        LANGUAGE + "embed_tokens",
        "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1",
        "lm_head",
    ):
        assert name(other) is None
    for index in (2, 0, 1):
        (tmp_path / f"{index}.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("")
    assert [path.name for path in calibrate_scales.image_files(tmp_path, 2)] == ["0.jpg", "1.jpg"]
    assert [path.name for path in calibrate_scales.image_files(tmp_path, 1, 2)] == ["2.jpg"]
    with pytest.raises(ValueError, match="fewer than 4"):
        calibrate_scales.image_files(tmp_path, 4)
    with pytest.raises(SystemExit):
        calibrate_scales.main(["--help"])


def test_fp8_recipe_quantizes_every_decoder_projection_except_outliers():
    recipe = decoder_quantization(_config(), _norm(), "fp8")
    entry = SCALES[KEY]["scales"]
    assert recipe.input_scales == {n: v for n, v in entry.items() if v is not None}
    assert len(recipe.input_scales) == 40 * 7 - len(OUTLIERS)
    assert recipe.quantized(LANGUAGE + "layers.0.mlp.up_proj")
    for other in (
        "layers.0.mlp.up_proj",
        LANGUAGE + "layers.6.mlp.down_proj",
        "lm_head",
        "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1",
    ):
        assert not recipe.quantized(other)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    target = "layers.3.mlp.up_proj"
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
            decoder_quantization(_config(), _norm(), "fp8")
    entry = dict(SCALES[KEY]["scales"], **{target: None})
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
    assert target not in decoder_quantization(_config(), _norm(), "fp8").input_scales


def test_other_configs_checkpoints_and_quantizations_are_rejected():
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(_config(), _norm(head), "fp8")
    with pytest.raises(NotImplementedError, match="granite4_vision-h2560-l32-i8192"):
        decoder_quantization(_config(32), _norm(), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(_config(), _norm(), unsupported)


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
    "precision, quantization_name, message",
    [
        ("bf16", "int8", "quantization must be none or fp8"),
        ("bf16", "nvfp4", "quantization must be none or fp8"),
        ("fp32", "fp8", "requires precision bf16"),
    ],
)
def test_build_rejects_unsupported_quantization(tmp_path, precision, quantization_name, message):
    from tensorrt_model_connect import BuildRequest

    from families.granite4_vision.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "x.bundle",
        family="granite4_vision",
        task="images_text_to_text",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_projection_has_fp8_weights_and_tracks_the_bf16_projection():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.granite4_vision.graph import Graph

    name = LANGUAGE + "layers.0.mlp.up_proj"
    rng = np.random.default_rng(0)
    weights = {name + ".weight": (rng.standard_normal((128, 64)) / 8).astype(np.float32)}
    rows = rng.standard_normal((1, 5, 64)).astype(np.float32)
    recipe = QuantContext({"layers.0.mlp.up_proj": float(np.abs(rows).max()) / 448})
    logger = trt.Logger(trt.Logger.WARNING)
    outputs = {}
    for label, quant in (("bf16", None), ("fp8", recipe)):
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        settings = builder.create_builder_config()
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant is not None:
            quant.configure(settings)
        graph = Graph(network, weights, trt.bfloat16, quant)
        value = network.add_input("value", trt.float32, rows.shape)
        result = graph.linear(value, name, bias=False)
        assert result.dtype == trt.float32
        result.name = "projection"
        network.mark_output(result)
        engine = trt.Runtime(logger).deserialize_cuda_engine(
            builder.build_serialized_network(network, settings)
        )
        context = engine.create_execution_context()
        tensors = {
            "value": torch.tensor(rows, device="cuda"),
            "projection": torch.empty((1, 5, 128), device="cuda"),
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
