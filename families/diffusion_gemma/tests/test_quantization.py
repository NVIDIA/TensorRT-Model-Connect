# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the routed experts: scales, recipe and graph."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.diffusion_gemma import calibrate_scales
from families.diffusion_gemma.config import Config
from families.diffusion_gemma.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    LayerQuantization,
    final_norm_head,
    layer_quantization,
    load_activation_scales,
    quantize_fp8_weight,
    scale_key,
)

DATA = Path(__file__).parent / "data"
FAMILY = Path(__file__).parents[1]


def _config() -> Config:
    return Config.from_dict(json.loads((DATA / "diffusiongemma-26b-a4b-config.json").read_text()))


def _table() -> dict:
    return json.loads((FAMILY / ACTIVATION_SCALES_FILENAME).read_text())


def test_scale_file_covers_every_layer_of_the_checkpoint():
    text = _config().text_config
    entry = _table()[scale_key(text)]
    assert scale_key(text) == "diffusion_gemma-h2816-l30-e128-i704"
    assert len(entry["final_norm_head"]) == 8
    expected = {
        f"layer.{layer}.{stem}"
        for layer in range(text["num_hidden_layers"])
        for stem in PROJECTIONS
    }
    assert set(entry["scales"]) == expected
    assert all(np.isfinite(value) and value > 0 for value in entry["scales"].values())
    scales = load_activation_scales(text, entry["final_norm_head"])
    assert scales == entry["scales"]
    quantization = layer_quantization(scales, 3)
    assert (quantization.gate_up_scale, quantization.down_scale) == (
        scales["layer.3.experts_gate_up"],
        scales["layer.3.experts_down"],
    )


def test_other_checkpoint_or_config_is_refused():
    text = _config().text_config
    head = _table()[scale_key(text)]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        load_activation_scales(text, [value + 1.0 for value in head])
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        load_activation_scales({**text, "num_hidden_layers": 2}, head)


def test_final_norm_head_reads_float32_values():
    assert final_norm_head(np.arange(12, dtype=np.float32)) == [float(value) for value in range(8)]


def test_fp8_weight_scale_and_round_trip():
    pytest.importorskip("torch")
    weight = np.random.default_rng(0).standard_normal((4, 8, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative rounding error at most 2**-4.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2.0**-4 + scale * 2.0**-9)


def test_fp8_weight_scale_has_a_floor_and_refuses_nonfinite_weights():
    pytest.importorskip("torch")
    packed, scale = quantize_fp8_weight(np.zeros((2, 4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((2, 4, 16), np.float32)
    weight[1, 2, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def _request(**overrides):
    values = dict(
        family="diffusion_gemma",
        task="text_continuation",
        backend="trt",
        precision="fp32",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="fp8",
        dynamic_kv_cache=False,
        fp32_layers=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir="/nonexistent",
        max_sequence_length=512,
        verbose=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_builder_refuses_unknown_quantization_and_quantized_checkpoints(tmp_path):
    from families.diffusion_gemma.model import build

    with pytest.raises(ValueError, match="none or fp8"):
        build(_request(quantization="int4"), writer=None)
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        build(_request(model_dir=str(tmp_path)), writer=None)


def test_calibration_tool_converts_nvfp4_input_scales():
    assert calibrate_scales.fp8_scale([0.5, 2.0, 1.0]) == 12.0
    with pytest.raises(ValueError, match="finite and positive"):
        calibrate_scales.fp8_scale([0.5, 0.0])
    names = calibrate_scales.source_names(7, 4, "experts_gate_up")
    assert len(names) == 8 and names[0] == "model.decoder.layers.7.experts.0.gate_proj.input_scale"
    assert calibrate_scales.source_names(7, 4, "experts_down")[-1] == (
        "model.decoder.layers.7.experts.3.down_proj.input_scale"
    )
    assert set(calibrate_scales.SOURCE_PROJECTIONS) == set(PROJECTIONS)
    with pytest.raises(SystemExit):
        calibrate_scales.main(["--help"])


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_expert_matmul_preserves_outliers_and_small_values():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("a CUDA GPU is required")
    trt = pytest.importorskip("tensorrt")
    from families.diffusion_gemma.graph import _create, _serialize
    from families.diffusion_gemma.tests.test_graph_reference import _run

    # The large row needs additional exponent range. The next row contains
    # a rounding midpoint and the smallest subnormal, so it needs the
    # correction product and its own scale.
    values = np.zeros((1, 3, 32), np.float32)
    values[0, 0, :2] = (32768.0, -512.0)
    values[0, 1, :2] = (1.0625, 2.0**-9)
    weights = np.stack((np.eye(32, dtype=np.float32), -np.eye(32, dtype=np.float32)))
    _, builder, network, settings = _create("fp32", False)
    activation = network.add_input("activation", trt.float32, values.shape)
    quantization = LayerQuantization(1.0, 1.0)
    output = quantization.matmul(network, activation, weights, input_scale=1.0)
    output.name = "product"
    network.mark_output(output)
    plan = _serialize(builder, network, settings, builder.create_optimization_profile(), [])
    actual = _run(plan, {"activation": values})["product"]
    np.testing.assert_allclose(actual, values @ weights.transpose(0, 2, 1), rtol=1e-6, atol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_experts_build_real_fp8_weights_and_track_the_unquantized_graph():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("a CUDA GPU is required")
    trt = pytest.importorskip("tensorrt")
    from families.diffusion_gemma.graph import Graph, _create, _experts, _mark, _serialize
    from families.diffusion_gemma.tests.test_graph_reference import _run

    hidden, width, experts, tokens = 64, 32, 4, 8
    config = {
        "hidden_size": hidden,
        "top_k_experts": 2,
        "moe_intermediate_size": width,
        "rms_norm_eps": 1e-6,
    }
    rng = np.random.default_rng(1)
    weights = {
        "experts.gate_up_proj": (rng.standard_normal((experts, 2 * width, hidden)) * 0.1).astype(
            np.float32
        ),
        "experts.down_proj": (rng.standard_normal((experts, hidden, width)) * 0.1).astype(
            np.float32
        ),
        "pre_feedforward_layernorm_2.weight": np.ones(hidden, np.float32),
        "post_feedforward_layernorm_2.weight": np.ones(hidden, np.float32),
        "router.scale": np.ones(hidden, np.float32),
        "router.per_expert_scale": np.ones(experts, np.float32),
        "router.proj.weight": rng.standard_normal((experts, hidden)).astype(np.float32),
    }
    inputs = {"hidden_states": rng.standard_normal((tokens, hidden)).astype(np.float32)}

    def run(quantization):
        logger, builder, network, settings = _create("fp32", False)
        if quantization is not None:
            quantization.configure(settings)
        graph = Graph(network, config, weights, "fp32")
        value = network.add_input("hidden_states", graph.dtype, (tokens, hidden))
        _mark(graph, _experts(graph, value, quantization), "routed")
        plan = _serialize(
            builder, network, settings, builder.create_optimization_profile(), graph.buffers
        )
        return plan, _run(plan, inputs)["routed"]

    _, plain = run(None)
    # Normalized inputs stay within +-8; GELU products within +-4.
    quantized_plan, quantized = run(LayerQuantization(8.0 / FP8_E4M3_MAX, 4.0 / FP8_E4M3_MAX))
    assert np.isfinite(quantized).all()
    cosine = float(np.sum(plain * quantized) / np.linalg.norm(plain) / np.linalg.norm(quantized))
    assert cosine > 0.99
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(quantized_plan)
    information = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "fp8" in information.lower() or "e4m3" in information.lower()
