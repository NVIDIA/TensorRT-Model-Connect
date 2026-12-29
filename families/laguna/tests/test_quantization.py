# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Laguna feed-forward blocks."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorrt")

from families.laguna import calibrate_scales, quantization  # noqa: E402
from families.laguna.config import parse_config  # noqa: E402
from families.laguna.tests.test_checkpoint_and_rope import tiny_raw_config  # noqa: E402

SCALES = json.loads(
    (Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME).read_text()
)
# The decoder config of poolside/Laguna-XS.2.
XS2 = SimpleNamespace(
    hidden_size=2048,
    num_hidden_layers=40,
    num_experts=256,
    moe_intermediate_size=512,
    mlp_layer_types=("dense",) + ("sparse",) * 39,
)
KEY = "laguna-h2048-l40-e256-i512"


def _norm(head=None):
    norm = np.ones(2048, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_recipe_quantizes_every_feed_forward_projection_and_nothing_else():
    cfg = parse_config(
        tiny_raw_config(
            num_hidden_layers=2,
            num_attention_heads_per_layer=[2, 4],
            layer_types=["full_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
        )
    )
    assert quantization.quantized_keys(cfg) == [
        "layer.0.mlp.gate_proj",
        "layer.0.mlp.up_proj",
        "layer.0.mlp.down_proj",
        "layer.1.shared.gate_proj",
        "layer.1.shared.up_proj",
        "layer.1.shared.down_proj",
        "layer.1.experts.gate_proj",
        "layer.1.experts.up_proj",
        "layer.1.experts.down_proj",
    ]
    # Every gate and up projection of a layer reads the same rows: one input scale.
    assert quantization.scale_names(cfg) == [
        "model.layers.0.mlp.down",
        "model.layers.0.mlp.in",
        "model.layers.1.mlp.experts.down",
        "model.layers.1.mlp.in",
        "model.layers.1.mlp.shared_experts.down",
    ]
    assert {quantization.scale_name(k) for k in quantization.quantized_keys(cfg)} == set(
        quantization.scale_names(cfg)
    )


def test_committed_scales_cover_laguna_xs2():
    scales = quantization.load_activation_scales(XS2, _norm())
    assert sorted(scales) == quantization.scale_names(XS2)
    assert len(scales) == 2 + 39 * 3
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_checkpoint_raises():
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.load_activation_scales(XS2, _norm([0.0] * 8))
    other = SimpleNamespace(**{**vars(XS2), "num_hidden_layers": 20})
    with pytest.raises(NotImplementedError, match="laguna-h2048-l20"):
        quantization.load_activation_scales(other, _norm())


def test_invalid_scale_is_rejected(monkeypatch):
    table = json.loads(json.dumps(SCALES))
    table[KEY]["scales"]["model.layers.5.mlp.experts.down"] = None
    monkeypatch.setattr(quantization.json, "loads", lambda _text: table)
    with pytest.raises(ValueError, match="layers.5.mlp.experts.down"):
        quantization.load_activation_scales(XS2, _norm())


def test_fp8_weight_scale_is_per_tensor_or_per_expert_and_round_trips():
    import ml_dtypes

    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape and scale.shape == (1,)
    assert scale[0] == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[0]
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale[0] * 2**-9)

    experts = (
        rng.standard_normal((3, 8, 16)).astype(np.float32) * np.array([1, 10, 100])[:, None, None]
    )
    packed, scales = quantization.quantize_fp8_weight(experts)
    assert scales.shape == (3,)
    np.testing.assert_allclose(scales, np.abs(experts).max(axis=(1, 2)) / 448, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scales[:, None, None]
    np.testing.assert_allclose(restored, experts, rtol=2**-4, atol=float(scales.max()) * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantization.quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale[0] == quantization.WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 2] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantization.quantize_fp8_weight(weight)


def test_calibration_names_match_the_recipe():
    cfg = parse_config(
        tiny_raw_config(
            num_hidden_layers=2,
            num_attention_heads_per_layer=[2, 4],
            layer_types=["full_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
        )
    )
    names = [
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.shared_experts.gate_proj",
        "model.layers.1.mlp.shared_experts.up_proj",
        "model.layers.1.mlp.shared_experts.down_proj",
        "model.layers.1.mlp.experts",
        "model.layers.1.mlp.gate",
        "model.layers.1.self_attn.g_proj",
        "model.layers.1.self_attn.o_proj",
    ]
    mapped = {calibrate_scales.scale_name(name) for name in names} - {None}
    assert sorted(mapped) == quantization.scale_names(cfg)
    for name in (
        "model.layers.0.mlp.up_proj",
        "model.layers.1.mlp.gate",
        "model.layers.1.self_attn.g_proj",
    ):
        assert calibrate_scales.scale_name(name) is None


def test_routed_expert_maximum_covers_only_routed_tokens():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    experts, hidden, inner = 4, 8, 6
    gate_up = rng.standard_normal((experts, 2 * inner, hidden))
    module = SimpleNamespace(
        gate_up_proj=torch.tensor(gate_up, dtype=torch.float32),
        act_fn=torch.nn.functional.silu,
    )
    rows = torch.tensor(rng.standard_normal((5, hidden)), dtype=torch.float32)
    rows[4] *= 100
    top_k = torch.tensor([[0, 2], [2, 3], [0, 3], [2, 0], [1, 1]])

    def brute_force(routed: dict[int, list[int]]) -> float:
        largest = 0.0
        for expert, tokens in routed.items():
            gate, up = (rows[tokens] @ module.gate_up_proj[expert].T).chunk(2, dim=-1)
            largest = max(largest, float((torch.nn.functional.silu(gate) * up).abs().max()))
        return largest

    routed = {0: [0, 2, 3], 1: [4], 2: [0, 1, 3], 3: [1, 2]}
    actual = calibrate_scales.routed_expert_maximum(module, rows, top_k)
    assert actual == pytest.approx(brute_force(routed))
    # The large row counts only for the expert it is routed to.
    without = calibrate_scales.routed_expert_maximum(module, rows[:4], top_k[:4])
    assert without == pytest.approx(brute_force({0: [0, 2, 3], 2: [0, 1, 3], 3: [1, 2]}))
    assert without < actual


def _request(tmp_path: Path, **overrides):
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "laguna.bundle",
        family="laguna",
        task="text_continuation",
        precision="bf16",
    )
    return dataclasses.replace(request, **overrides)


@pytest.mark.parametrize(
    ("files", "overrides", "error", "message"),
    [
        (
            {"quantization_config": {"quant_method": "compressed-tensors"}},
            {},
            ValueError,
            "already quantized",
        ),
        (
            {"quantization_config": {"quant_method": "compressed-tensors"}},
            {"quantization": "fp8"},
            ValueError,
            "already quantized",
        ),
        ({"hf_quant_config": True}, {"quantization": "fp8"}, ValueError, "already quantized"),
        ({}, {"quantization": "fp8", "precision": "fp32"}, ValueError, "precision=bf16"),
        ({}, {"quantization": "int4"}, NotImplementedError, "int4"),
    ],
)
def test_build_rejects_a_checkpoint_that_does_not_match_the_quantization(
    tmp_path: Path, files, overrides, error, message
):
    from families.laguna import model

    config = tiny_raw_config()
    if "quantization_config" in files:
        config["quantization_config"] = files["quantization_config"]
    if files.get("hf_quant_config"):
        (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": {}}))
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(error, match=message):
        model.build(_request(tmp_path, **overrides), writer=None)


def _engine_product(context, x, weight, key):
    """Run ``graph.product`` on ``x`` in a tiny strongly typed engine; float32 result."""
    import tensorrt as trt
    import torch

    from families.laguna.graph import _Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(network, trt.bfloat16, context)
    operand = network.add_input("x", trt.bfloat16, tuple(x.shape))
    output = graph.cast(graph.product(operand, {key: weight}, key), trt.float32)
    output.name = "result"
    network.mark_output(output)
    config = builder.create_builder_config()
    if context is not None:
        context.configure(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    source = torch.as_tensor(x, dtype=torch.float32).to("cuda", torch.bfloat16)
    result = torch.empty(tuple(output.shape), device="cuda", dtype=torch.float32)
    assert execution.set_tensor_address("x", source.data_ptr())
    assert execution.set_tensor_address("result", result.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy(), source.float().cpu().numpy()


def _require_gpu(major: int):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < major:
        pytest.skip(f"requires a GPU with compute capability {major}.x or newer")


def _cosine(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_products_follow_the_unquantized_products():
    import ml_dtypes

    _require_gpu(9)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 5, 64)).astype(np.float32)
    magnitudes = np.array([1e-3, 1.0, 30.0], np.float32)[:, None, None]
    weight = (rng.standard_normal((3, 32, 64)) * magnitudes).astype(ml_dtypes.bfloat16)
    amax = float(np.abs(x).max())
    context = quantization.QuantContext(
        {"model.layers.1.mlp.in": amax / 448, "model.layers.0.mlp.in": amax / 448}
    )
    key = "layer.1.experts.gate_proj"
    actual, rounded = _engine_product(context, x, weight, key)
    unquantized, _ = _engine_product(None, x, weight, key)
    expected = rounded @ np.swapaxes(weight.astype(np.float32), 1, 2)
    assert actual.shape == unquantized.shape == (3, 5, 32)
    for expert in range(3):
        # Each expert's own weight scale is applied: tiny and large experts both survive.
        assert _cosine(unquantized[expert], expected[expert]) > 0.9999
        assert _cosine(actual[expert], expected[expert]) > 0.998
        ratio = np.linalg.norm(actual[expert]) / np.linalg.norm(expected[expert])
        assert ratio == pytest.approx(1.0, abs=0.03)

    dense = weight[2]
    actual, rounded = _engine_product(context, x[0], dense, "layer.0.mlp.gate_proj")
    assert actual.shape == (5, 32)
    assert _cosine(actual, rounded @ dense.astype(np.float32).T) > 0.998
