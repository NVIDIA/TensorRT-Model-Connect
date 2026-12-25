# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the CogVideoX transformer: recipe, scales, rejected inputs, tiny engine."""

import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.cogvideo import calibrate_fp8_scales, quantization
from families.cogvideo.quantization import (
    ACTIVATION_SCALES_FILENAME,
    EDGE_BLOCKS,
    IDENTITY_TENSOR,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    kind,
    projections,
    quantize_fp8_weight,
    scale_key,
    transformer_quantization,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
CONFIG = SimpleNamespace(num_heads=30, head_dim=64, num_layers=30)
KEY = "cogvideo-h1920-l30"


class _Weights(dict):
    def names(self):
        return set(self)


def _weights(identity=None, extra=()):
    bias = np.zeros(1920, np.float32)
    bias[:8] = SCALES[KEY]["identity"] if identity is None else identity
    weights = _Weights({IDENTITY_TENSOR: bias})
    for name in projections(30):
        weights[f"{name}.weight"] = np.ones((4, 16), np.float32)
    for name in extra:
        weights[name] = np.ones(1, np.float32)
    return weights


def _with_scales(monkeypatch, tmp_path, scales):
    table = {KEY: {"identity": SCALES[KEY]["identity"], "scales": scales}}
    (tmp_path / ACTIVATION_SCALES_FILENAME).write_text(json.dumps(table))
    monkeypatch.setattr(quantization, "__file__", str(tmp_path / "quantization.py"))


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


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR > 0 and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_recipe_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(30, 64, 30)]
    identity = SCALES[KEY]["identity"]
    assert len(identity) == 8 and all(float(np.float32(value)) == value for value in identity)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projections(30))
    for stem in RECIPE:
        values = [v for name, v in entry.items() if name.endswith("." + stem)]
        assert len(values) == 30 - 2 * EDGE_BLOCKS
        assert all(v is not None and np.isfinite(v) and v > 0 for v in values)
        assert max(values) < quantization.OUTLIER_RATIO * statistics.median(values)


def test_recipe_quantizes_every_listed_projection_and_no_attention_output():
    recipe = transformer_quantization(_weights(), CONFIG, "fp8")
    assert set(recipe.input_scales) == set(projections(30))
    assert len(recipe.input_scales) == len(RECIPE) * (30 - 2 * EDGE_BLOCKS)
    assert not any("to_out" in name for name in recipe.input_scales)
    assert all(recipe.quantized(name) for name in projections(30))
    assert not recipe.quantized("transformer_blocks.0.norm1.linear")
    assert not recipe.quantized("proj_out")


def test_kind_groups_projections_across_blocks():
    assert kind("transformer_blocks.7.ff.net.2") == "transformer_blocks.N.ff.net.2"
    assert kind("transformer_blocks.12.attn1.to_q") == "transformer_blocks.N.attn1.to_q"


def test_null_scale_keeps_the_projection_unquantized(monkeypatch, tmp_path):
    scales = dict(SCALES[KEY]["scales"])
    name = projections(30)[0]
    scales[name] = None
    _with_scales(monkeypatch, tmp_path, scales)
    recipe = transformer_quantization(_weights(), CONFIG, "fp8")
    assert not recipe.quantized(name)
    assert len(recipe.input_scales) == len(projections(30)) - 1


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "0.1"])
def test_invalid_scale_is_rejected(monkeypatch, tmp_path, bad):
    scales = dict(SCALES[KEY]["scales"])
    scales[projections(30)[0]] = bad
    _with_scales(monkeypatch, tmp_path, scales)
    with pytest.raises(ValueError, match="finite and positive"):
        transformer_quantization(_weights(), CONFIG, "fp8")


def test_missing_scale_entry_is_rejected(monkeypatch, tmp_path):
    scales = dict(SCALES[KEY]["scales"])
    del scales[projections(30)[-1]]
    _with_scales(monkeypatch, tmp_path, scales)
    with pytest.raises(ValueError, match="no entry"):
        transformer_quantization(_weights(), CONFIG, "fp8")


def test_all_null_scales_match_no_projection(monkeypatch, tmp_path):
    _with_scales(monkeypatch, tmp_path, dict.fromkeys(projections(30)))
    with pytest.raises(RuntimeError, match="matched no projection"):
        transformer_quantization(_weights(), CONFIG, "fp8")


def test_other_config_and_other_checkpoint_are_refused():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        transformer_quantization(
            _weights(), SimpleNamespace(num_heads=48, head_dim=64, num_layers=42), "fp8"
        )
    with pytest.raises(NotImplementedError, match="cogvideo-h1920-l30"):
        transformer_quantization(_weights(identity=[0.5] * 8), CONFIG, "fp8")


def test_already_quantized_checkpoint_and_missing_weight_are_refused():
    name = projections(30)[0]
    with pytest.raises(ValueError, match="already quantized"):
        transformer_quantization(_weights(extra=(f"{name}.weight_scale",)), CONFIG, "fp8")
    weights = _weights()
    del weights[f"{name}.weight"]
    with pytest.raises(ValueError, match=f"no {name}.weight"):
        transformer_quantization(weights, CONFIG, "fp8")


@pytest.mark.parametrize("mode", ["nvfp4", "int8", "none"])
def test_other_quantization_modes_are_refused(mode):
    with pytest.raises(ValueError, match="none or fp8"):
        transformer_quantization(_weights(), CONFIG, mode)


def test_build_accepts_fp8_and_refuses_other_quantizations(monkeypatch):
    from families.cogvideo import model

    assert model.QUANTIZATIONS == ("none", "fp8")
    request = SimpleNamespace(
        task="text_to_video",
        backend="trt",
        precision="fp16",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        mtp_seq_len=None,
    )
    with pytest.raises(NotImplementedError, match="none or fp8"):
        model.build(request, writer=None)


def test_configure_keeps_detailed_layer_names():
    import tensorrt as trt

    config = SimpleNamespace(profiling_verbosity=None)
    QuantContext({}).configure(config)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def test_scales_from_amax_divides_by_448_and_nulls_outliers():
    names = [f"transformer_blocks.{i}.ff.net.2" for i in range(5)]
    amax = {name: 4.48 for name in names}
    amax[names[2]] = 4.48 * (quantization.OUTLIER_RATIO + 1)
    scales = calibrate_fp8_scales.scales_from_amax(amax, names)
    assert scales[names[0]] == pytest.approx(0.01)
    assert scales[names[2]] is None
    with pytest.raises(RuntimeError, match="no input"):
        calibrate_fp8_scales.scales_from_amax({names[0]: 1.0}, names)


def test_calibration_cli_writes_the_scale_table(monkeypatch, tmp_path):
    root = tmp_path / "ckpt"
    monkeypatch.setattr(
        calibrate_fp8_scales,
        "load_checkpoint",
        lambda path: SimpleNamespace(transformer=CONFIG),
    )
    weights = _weights()

    class _Directory:
        def __init__(self, path):
            assert path == root / "transformer"

        def __getitem__(self, name):
            return weights[name]

        def close(self):
            pass

    monkeypatch.setattr(calibrate_fp8_scales, "SafetensorsDirectory", _Directory)
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda path: dict.fromkeys(projections(30), 8.96)
    )
    output = tmp_path / "scales.json"
    calibrate_fp8_scales.main([str(root), "--output", str(output)])
    table = json.loads(output.read_text())
    assert table[KEY]["identity"] == SCALES[KEY]["identity"]
    assert len(table[KEY]["scales"]) == len(projections(30))
    assert all(value == pytest.approx(0.02) for value in table[KEY]["scales"].values())


def test_tiny_fp8_linear_engine_matches_fp16():
    pytest.importorskip("torch")
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from families.cogvideo.graph_ops import Graph

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
    bias = (rng.standard_normal(64) * 0.1).astype(np.float32)
    x_host = rng.standard_normal((1, 8, 32)).astype(np.float32)
    outputs = {}
    for label in ("fp16", "fp8", "fp8_scaled"):
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph = Graph(network, "fp16")
        x = network.add_input("x", trt.float32, (1, 8, 32))
        x16 = graph.cast(x, trt.float16)
        if label == "fp16":
            y = graph.linear(x16, weight, bias)
        else:
            quant = QuantContext({"p": float(np.abs(x_host).max()) / 448})
            if label == "fp8":
                y = quant.linear(graph, x16, weight, bias, "p")
            else:
                y = quant.linear(graph, x16, weight, None, "p", weight_multiplier=1 / 32)
        y = graph.cast(y, trt.float32)
        y.name = "y"
        network.mark_output(y)
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        x_dev = torch.from_numpy(x_host).cuda()
        y_dev = torch.empty((1, 8, 64), device="cuda")
        context.set_tensor_address("x", x_dev.data_ptr())
        context.set_tensor_address("y", y_dev.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = y_dev.cpu().numpy()
    reference = x_host @ weight.T + bias
    error = np.linalg.norm(outputs["fp8"] - reference) / np.linalg.norm(reference)
    assert 1e-3 < error < 0.08
    np.testing.assert_allclose(
        outputs["fp8_scaled"] * 32, outputs["fp8"] - bias, rtol=0.02, atol=0.02
    )
    assert np.linalg.norm(outputs["fp16"] - reference) / np.linalg.norm(reference) < 2e-3
