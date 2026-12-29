# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmniGen FP8 self-quantization: recipe, weight format, scale table, tool and build."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from tools.variant_coverage import covers_variant

from .. import calibrate_fp8_scales
from .. import quantization as quantization_module
from ..quantization import (
    ACTIVATION_SCALES_FILENAME,
    SCALE_KEY,
    QuantContext,
    configure_build,
    is_quantized,
    quant_context,
    quantize_fp8_weight,
    quantized_names,
)


def test_recipe_selects_qkv_and_mlp_of_every_layer():
    names = quantized_names()
    assert len(names) == 32 * 5
    for suffix in ("self_attn.to_q", "self_attn.to_k", "self_attn.to_v", "mlp.gate_up_proj", "mlp.down_proj"):
        assert is_quantized(f"layers.0.{suffix}") and is_quantized(f"layers.31.{suffix}")
    for name in ("layers.0.self_attn.to_out.0", "time_token.linear_1", "t_embedder.linear_2",
                 "norm_out.linear", "proj_out", "layers.0.input_layernorm"):
        assert not is_quantized(name)


def test_committed_scales_cover_the_recipe():
    table = json.loads((Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {SCALE_KEY}
    assert sorted(table[SCALE_KEY]) == quantized_names()
    assert all(np.isfinite(value) and value > 0 for value in table[SCALE_KEY].values())


def test_fp8_weight_round_trip():
    weight = np.random.default_rng(0).normal(0, 0.02, (64, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    large = np.abs(weight) > 2**-6 * 448.0 * scale
    assert np.all(np.abs(restored - weight)[large] <= np.abs(weight)[large] / 16 + 1e-12)
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_quant_context_uses_the_committed_scales():
    context = quant_context("fp8")
    assert all(context.should_quantize(name) for name in quantized_names())
    assert not context.should_quantize("layers.0.self_attn.to_out.0")


def test_quant_context_rejects_a_bad_table(monkeypatch):
    scales = {name: 0.01 for name in quantized_names()}
    scales.pop("layers.0.mlp.down_proj")
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key=SCALE_KEY: scales)
    with pytest.raises(ValueError, match="no activation scale"):
        quant_context("fp8")
    scales["layers.0.mlp.down_proj"] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        quant_context("fp8")
    for quantization in ("nvfp4", "int4"):
        with pytest.raises(NotImplementedError, match="fp8"):
            quant_context(quantization)
    monkeypatch.undo()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization_module.load_activation_scales("another")


def test_configure_build_turns_off_dual_gemm_when_listed():
    import tensorrt as trt

    for routes, route in (("peep:match_dual_gemm", "-peep:match_dual_gemm=off"), ("", "")):
        config = SimpleNamespace(profiling_verbosity=None, all_build_routes=routes, build_route="")
        configure_build(config)
        assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
        assert config.build_route == route


def test_calibration_tool_images_and_prompts(tmp_path):
    for name in ("b.jpg", "a.jpg", "c.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in calibrate_fp8_scales.select_images(tmp_path, 2)] == ["a.jpg", "b.jpg"]
    with pytest.raises(ValueError, match="need 3"):
        calibrate_fp8_scales.select_images(tmp_path, 3)
    assert all("<img><|image_1|></img>" in prompt for prompt in calibrate_fp8_scales.PROMPTS)


def _run_projection(quant, weight, activation):
    import tensorrt as trt
    import torch

    from ..graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    weights = {("layers.0.mlp.gate_up_proj.weight", weight.shape): weight.astype(ml_dtypes.bfloat16)}
    graph = Graph(network, weights, quant)
    x = graph.cast(graph.input("x", activation.shape), trt.bfloat16)
    graph.output(graph.linear(x, "layers.0.mlp.gate_up_proj", weight.shape[0], bias=False), "y")
    config = builder.create_builder_config()
    if quant is not None:
        configure_build(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(activation).cuda()
    out = torch.empty((*activation.shape[:-1], weight.shape[0]), device="cuda")
    context.set_tensor_address("x", source.data_ptr())
    context.set_tensor_address("y", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out.cpu()


@covers_variant(precision="bf16", quantization="fp8")
@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_projection_tracks_bf16():
    import torch

    rng = np.random.default_rng(2)
    weight = rng.normal(0, 0.05, (256, 128)).astype(np.float32)
    activation = rng.normal(0, 1, (1, 96, 128)).astype(np.float32)
    name = "layers.0.mlp.gate_up_proj"
    quant = QuantContext({name: float(np.abs(activation).max()) / 448.0})
    reference = _run_projection(None, weight, activation)
    actual = _run_projection(quant, weight, activation)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), reference.flatten(), dim=0)
    assert cosine > 0.995
