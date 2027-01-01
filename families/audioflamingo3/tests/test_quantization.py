# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Audio Flamingo 3 decoder: recipe, scales, calibration data, refused requests and a
tiny FP8 engine."""

from types import SimpleNamespace

import numpy as np
import pytest

from families.audioflamingo3 import model as af3_model
from tools.variant_coverage import covers_variant
from families.audioflamingo3.quantization import (
    CALIBRATION_REQUESTS,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    PROJECTIONS,
    QuantContext,
    calibration_song,
    checked_scales,
    decoder_quantization,
    language_projections,
    projection_names,
    quantize_fp8_weight,
    scales_from_amax,
)


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_bf16_weight_is_read_exactly():
    import ml_dtypes

    weight = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(4, 16).astype(ml_dtypes.bfloat16)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(2.0 / FP8_E4M3_MAX)
    assert packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32).max() == FP8_E4M3_MAX


@pytest.mark.parametrize("value", [0.0, np.inf, np.nan])
def test_weight_without_a_finite_positive_amax_is_rejected(value):
    weight = np.zeros((4, 16), np.float32)
    weight[1, 3] = value
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_recipe_covers_every_decoder_projection():
    names = projection_names(28)
    assert len(names) == len(set(names)) == 28 * 7
    assert {name.split(".", 4)[4] for name in names} == set(PROJECTIONS)
    assert all(name.startswith("language_model.model.layers.") for name in names)


def test_activation_scale_is_amax_over_448_and_outliers_stay_bf16():
    amax = {name: 1.0 + 0.01 * index for index, name in enumerate(projection_names(5))}
    down = "language_model.model.layers.3.mlp.down_proj"
    amax[down] = 1.0 * OUTLIER_RATIO * 3
    scales = scales_from_amax(amax)
    assert scales[down] is None
    assert [name for name, scale in scales.items() if scale is None] == [down]
    for name, scale in scales.items():
        if scale is not None:
            assert scale == pytest.approx(amax[name] / FP8_E4M3_MAX)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_calibration_without_a_finite_positive_range_is_rejected(value):
    amax = dict.fromkeys(projection_names(1), 1.0)
    amax["language_model.model.layers.0.self_attn.k_proj"] = value
    with pytest.raises(ValueError, match="no finite input range"):
        scales_from_amax(amax)


def test_checked_scales_need_every_projection_and_skip_bf16_ones():
    scales = dict.fromkeys(projection_names(1), 0.5)
    scales["language_model.model.layers.0.mlp.down_proj"] = None
    checked = checked_scales(scales, 1)
    assert set(checked) == set(projection_names(1)) - {
        "language_model.model.layers.0.mlp.down_proj"
    }
    del scales["language_model.model.layers.0.self_attn.q_proj"]
    with pytest.raises(ValueError, match="no scale"):
        checked_scales(scales, 1)
    for bad in (True, 0.0, float("nan"), "1"):
        scales = dict.fromkeys(projection_names(1), 0.5)
        scales["language_model.model.layers.0.self_attn.v_proj"] = bad
        with pytest.raises(ValueError, match="finite and positive"):
            checked_scales(scales, 1)


def test_only_fp8_is_offered():
    with pytest.raises(ValueError, match="none or fp8"):
        decoder_quantization(None, 1, "nvfp4")


def test_calibration_songs_are_deterministic_and_differ_from_the_e2e_requests():
    from families.audioflamingo3.tests.inputs import synthetic_song

    assert len(CALIBRATION_REQUESTS) >= 8
    assert any(
        request["seconds"] > 30 for request in CALIBRATION_REQUESTS
    )  # more than one audio window
    request = CALIBRATION_REQUESTS[4]
    first, second = calibration_song(request, seed=7), calibration_song(request, seed=7)
    assert first.dtype == np.float32 and first.size == int(request["seconds"] * 16000)
    np.testing.assert_array_equal(first, second)
    assert float(np.abs(first).max()) == pytest.approx(0.8, rel=1e-6)
    e2e = synthetic_song(request["seconds"])
    assert not np.allclose(first, e2e)
    import json
    from pathlib import Path

    e2e_prompts = {
        case["prompt"]
        for path in (Path(__file__).parent / "manifests").glob("*.json")
        for case in json.loads(path.read_text(encoding="utf-8"))["testcases"]
    }
    assert not e2e_prompts & {request["prompt"] for request in CALIBRATION_REQUESTS}


def test_calibration_hooks_find_the_language_projections_only():
    class Module:
        pass

    paths = [
        f"model.language_model.layers.{layer}.{stem}" for layer in range(2) for stem in PROJECTIONS
    ]
    paths += [
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn",
        "lm_head",
        "model.multi_modal_projector.linear_1",
    ]
    modules = {path: Module() for path in paths}
    model = SimpleNamespace(named_modules=lambda: list(modules.items()))
    found = language_projections(model)
    assert set(found) == set(projection_names(2))
    assert (
        found["language_model.model.layers.1.mlp.up_proj"]
        is modules["model.language_model.layers.1.mlp.up_proj"]
    )


def _request(**changes):
    values = dict(
        task="audio_text_to_text",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="fp8",
        fp32_layers=None,
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        graph_transform=None,
        model_dir="/nonexistent",
        max_sequence_length=None,
        verbose=False,
    )
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"quantization": "nvfp4"}, "none or fp8"),
        ({"quantization": "int8"}, "none or fp8"),
        ({"precision": "fp32"}, "use precision bf16"),
    ],
)
def test_builder_refuses_other_quantizations(changes, message):
    with pytest.raises(ValueError, match=message):
        af3_model.build(_request(**changes), None)


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_tiny_fp8_projection_engine_matches_bf16():
    import ml_dtypes
    import tensorrt as trt
    import torch

    from families.audioflamingo3.graph import Graph, builder_config, new_network, serialize

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.1).astype(ml_dtypes.bfloat16)
    bias = (rng.standard_normal(64) * 0.1).astype(ml_dtypes.bfloat16)
    tensors = {"proj.weight": weight, "proj.bias": bias}
    checkpoint = SimpleNamespace(tensor=lambda name, shape: tensors[name].reshape(shape))
    x = (rng.standard_normal((8, 32))).astype(np.float32)
    amax = float(np.abs(x).max())
    builder, network, logger = new_network(False)
    quant = QuantContext({"proj": amax / FP8_E4M3_MAX})
    graph = Graph(network, trt.bfloat16, checkpoint, quant)
    data = network.add_input("x", trt.bfloat16, (8, 32))
    out = graph.fp32(graph.linear(data, "proj", 64, 32, bias=True))
    out.name = "y"
    network.mark_output(out)
    config = builder_config(builder, "bf16")
    quant.configure(config)
    plan = serialize(builder, network, config, "unit-test FP8 projection")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x_gpu = torch.tensor(x, dtype=torch.bfloat16, device="cuda")
    y_gpu = torch.empty((8, 64), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("x", x_gpu.data_ptr())
    assert context.set_tensor_address("y", y_gpu.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = x_gpu.float().cpu().numpy() @ weight.astype(np.float32).T + bias.astype(np.float32)
    actual = y_gpu.cpu().numpy()
    assert np.isfinite(actual).all()
    cosine = float((actual * expected).sum() / np.linalg.norm(actual) / np.linalg.norm(expected))
    assert cosine > 0.995
    assert not np.allclose(
        actual, expected, rtol=0, atol=1e-6
    )  # the product really went through FP8
