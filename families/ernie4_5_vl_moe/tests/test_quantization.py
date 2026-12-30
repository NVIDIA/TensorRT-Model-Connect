# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from .. import calibrate_fp8_scales, quantization
from ..checkpoint import ExpertBank
from ..config import TextConfig

torch = pytest.importorskip("torch")


def _bf16(values):
    return np.asarray(values, dtype=np.float32).astype(ml_dtypes.bfloat16)


def test_quantize_fp8_stack_stores_exact_e4m3_values_and_the_amax_scale():
    rng = np.random.default_rng(0)
    stack = _bf16(rng.standard_normal((3, 8, 16)) * 0.02)
    grid, scale = quantization.quantize_fp8_stack(stack)
    assert grid.dtype == np.float16 and grid.shape == (3, 8, 16)
    wide = stack.astype(np.float32)
    assert scale == pytest.approx(float(np.abs(wide).max()) / 448.0)
    roundtrip = torch.from_numpy(grid.astype(np.float32)).to(torch.float8_e4m3fn).float()
    np.testing.assert_array_equal(roundtrip.numpy(), grid.astype(np.float32))
    assert float(np.abs(grid).max()) == 448.0
    np.testing.assert_allclose(grid.astype(np.float32) * scale, wide, rtol=0.07, atol=scale)


def test_quantize_fp8_stack_rejects_zero_weights():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_stack(_bf16(np.zeros((1, 2, 2))))


def test_outlier_scales_are_per_bank_and_only_for_down_projections():
    scales = {
        quantization.scale_name(layer, bank, projection): 1.0
        for layer in range(1, 6)
        for bank in (0, 1)
        for projection in quantization.PROJECTIONS
    }
    scales["layer.3.text.down"] = 30.0
    scales["layer.4.text.gate_up"] = 30.0
    scales["layer.2.vision.down"] = 19.0
    result = quantization.outlier_scales(scales)
    assert result["layer.3.text.down"] is None
    assert result["layer.4.text.gate_up"] == 30.0
    assert result["layer.2.vision.down"] == 19.0


def _table(tmp_path, config, norm, **changes):
    key = quantization.scale_key(config, norm)
    scales = {
        quantization.scale_name(layer, 0, projection): 0.1
        for layer in range(1, config.layers)
        for projection in quantization.PROJECTIONS
    }
    scales.update(changes)
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({key: {"banks": ["text"], "scales": scales}}))
    return path


def test_load_activation_scales_checks_every_layer(tmp_path):
    config = TextConfig(layers=3)
    norm = np.ones(4, dtype=np.float32)
    table = quantization.load_activation_scales(config, norm, _table(tmp_path, config, norm))
    assert table["banks"] == (0,)
    path = _table(tmp_path, config, norm, **{"layer.2.text.gate_up": None})
    with pytest.raises(ValueError, match="no scale"):
        quantization.load_activation_scales(config, norm, path)
    path = _table(tmp_path, config, norm, **{"layer.1.text.down": -1.0})
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.load_activation_scales(config, norm, path)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.load_activation_scales(config, norm * 2, path)


def test_committed_scales_cover_the_text_experts_of_the_pinned_checkpoint():
    path = quantization.Path(quantization.__file__).with_name(
        quantization.ACTIVATION_SCALES_FILENAME
    )
    (entry,) = json.loads(path.read_text()).values()
    config = TextConfig()
    assert entry["banks"] == ["text"]
    expected = {
        quantization.scale_name(layer, 0, projection)
        for layer in range(1, config.layers)
        for projection in quantization.PROJECTIONS
    }
    assert set(entry["scales"]) == expected
    assert all(value is None or 0 < value < 448 for value in entry["scales"].values())


def test_quantized_checkpoint_is_rejected():
    weights = SimpleNamespace(tensors={"model.layers.1.mlp.experts.0.up_proj.input_scale": None})
    with pytest.raises(ValueError, match="already quantized"):
        quantization.quantize_ernie4_5_vl_moe_fp8(weights, TextConfig())


def test_context_quantizes_listed_banks_and_keeps_bf16_for_null_scales():
    context = quantization.ErnieVLFP8Context(
        (0,), {"layer.1.text.gate_up": 0.5, "layer.1.text.down": None}
    )
    assert context.quantizes(1, 0)
    assert not context.quantizes(0, 0)
    assert not context.quantizes(1, 1)
    rng = np.random.default_rng(1)
    packed = ExpertBank(
        _bf16(rng.standard_normal((2, 8, 4))), _bf16(rng.standard_normal((2, 4, 4)))
    )
    experts = context.experts(1, 0, packed)
    assert experts["gate_up"].input_scale == 0.5
    assert experts["down"] is None
    assert experts["down_bf16"] is packed.down


def test_calibration_sample_lengths():
    assert [calibrate_fp8_scales.token_limit(index) for index in range(8)] == [512] * 7 + [1024]
    assert calibrate_fp8_scales._CALIBRATED_BANKS == ("text",)


@pytest.mark.trt
def test_fp8_experts_match_the_dequantized_reference():
    import tensorrt as trt

    from ..decoder import _selected_experts
    from ..graph import Graph

    rng = np.random.default_rng(2)
    experts, width, middle, top = 4, 32, 16, 2
    packed = ExpertBank(
        _bf16(rng.standard_normal((experts, 2 * middle, width)) * 0.1),
        _bf16(rng.standard_normal((experts, width, middle)) * 0.1),
    )
    value = _bf16(rng.standard_normal((1, 1, width)))
    context = quantization.ErnieVLFP8Context(
        (0,), {"layer.1.text.gate_up": 4.0 / 448, "layer.1.text.down": 1.0 / 448}
    )
    chosen = context.experts(1, 0, packed)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    source = network.add_input("source", trt.bfloat16, value.shape)
    ids = graph.constant(np.array([2, 0], dtype=np.int32))
    graph.output(_selected_experts(graph, source, ids, chosen, context), "result")
    options = builder.create_builder_config()
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    inputs = torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16).cuda()
    output = torch.empty((top, 1, width), dtype=torch.bfloat16, device="cuda")
    execution.set_tensor_address("source", inputs.data_ptr())
    execution.set_tensor_address("result", output.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    def fake_quant(array, scale):
        quantized = torch.from_numpy(np.asarray(array, dtype=np.float32) / scale)
        return quantized.to(torch.float8_e4m3fn).float().numpy() * scale

    gate_up, down = chosen["gate_up"], chosen["down"]
    expected = []
    for expert in (2, 0):
        lhs = fake_quant(value.astype(np.float32)[0], gate_up.input_scale)
        projected = lhs @ (gate_up.grid[expert].astype(np.float32) * gate_up.weight_scale).T
        gate, up = projected[:, :middle], projected[:, middle:]
        inner = gate / (1 + np.exp(-gate)) * up
        inner = fake_quant(inner, down.input_scale)
        expected.append(inner @ (down.grid[expert].astype(np.float32) * down.weight_scale).T)
    np.testing.assert_allclose(
        output.float().cpu().numpy(), np.stack(expected), rtol=0.05, atol=0.02
    )
