# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight scales, the stored scale table, refusals and the FP8 GEMM."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.jetmoe import calibrate_fp8_scales as calibration
from families.jetmoe import quantization as quant
from families.jetmoe.config import read_config, tensor_shapes

# The config.json fields of JetMoE-8B that the scale table depends on.
JETMOE_8B = {
    "model_type": "jetmoe",
    "architectures": ["JetMoEForCausalLM"],
    "hidden_size": 2048,
    "ffn_hidden_size": 5632,
    "num_layers": 24,
    "kv_channels": 128,
    "num_attention_heads": 32,
    "num_key_value_heads": 16,
    "n_positions": 4096,
    "vocab_size": 32000,
    "moe_num_experts": 8,
    "moe_top_k": 2,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def _bf16_bits(values):
    import torch

    return torch.tensor(values, dtype=torch.float32).bfloat16().view(torch.uint16).numpy()


def _weights(config):
    return {name: None for name in tensor_shapes(config)}


def test_weight_scale_is_amax_over_448_and_round_trips():
    import torch

    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.02, (64, 32)).astype(np.float32)
    values[3, 5] = -0.75
    bits = _bf16_bits(values)
    packed, scale = quant.quantize_fp8_weight(bits)
    weight = torch.from_numpy(bits).view(torch.bfloat16).float()
    assert packed.dtype == np.uint8 and packed.shape == (64, 32)
    assert scale >= float(weight.abs().max()) / 448.0
    assert scale == pytest.approx(float(weight.abs().max()) / 448.0, rel=2.0**-7)
    assert torch.tensor(scale).bfloat16().float().item() == scale
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float() * scale
    # e4m3 keeps 3 mantissa bits: half a step is at most 1/16 of the value (or of 2**-6 * scale).
    bound = torch.maximum(weight.abs() / 16, torch.full_like(weight, scale * 2.0**-10))
    assert ((restored - weight).abs() <= bound).all()
    assert restored[3, 5].item() == pytest.approx(-0.75, rel=2.0**-4)


def test_all_zero_weight_uses_the_scale_floor():
    packed, scale = quant.quantize_fp8_weight(_bf16_bits(np.zeros((4, 4))))
    assert scale == quant.WEIGHT_SCALE_FLOOR
    assert not packed.any()


def test_recipe_quantizes_only_the_expert_input_projections():
    assert quant.LAYER_PROJECTIONS == ("mlp.input_linear",)
    for name in (
        "model.layers.3.mlp.output_linear",
        "model.layers.3.self_attention.experts.input_linear",
        "model.layers.3.self_attention.kv_proj",
    ):
        assert calibration.projection_name(name) is None


def test_stored_table_covers_the_8b_model():
    config = read_config(JETMOE_8B, None)
    assert quant.scale_key(config) == "jetmoe-h2048-l24-f5632-e8"
    table = quant.load_activation_scales(config)
    assert set(table) == set(quant.projections(config))
    assert len(table) == 24
    skipped = sorted(name for name, value in table.items() if value is None)
    assert skipped == []
    assert all(math.isfinite(v) and v > 0 for v in table.values() if v is not None)
    context = quant.make_quant_context(config, _weights(config))
    assert len(context.input_scales) == 24 - len(skipped)
    assert context.should_quantize("model.layers.0.mlp.input_linear")
    assert not context.should_quantize("model.layers.0.mlp.output_linear")
    assert not context.should_quantize("model.layers.0.self_attention.kv_proj")


def test_unknown_model_config_names_the_calibration_tool():
    config = read_config(dict(JETMOE_8B, num_layers=2), None)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quant.make_quant_context(config, _weights(config))


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda t: t.pop("model.layers.0.mlp.input_linear"), "does not match"),
        (lambda t: t.update({"model.layers.99.mlp.input_linear": 1.0}), "does not match"),
        (lambda t: t.update({"model.layers.0.mlp.output_linear": 1.0}), "does not match"),
        (lambda t: t.update({"model.layers.0.mlp.input_linear": float("nan")}), "finite"),
        (lambda t: t.update({"model.layers.0.mlp.input_linear": 0.0}), "positive"),
        (lambda t: t.update({"model.layers.0.mlp.input_linear": True}), "number"),
    ],
)
def test_bad_scale_tables_are_refused(monkeypatch, change, error):
    config = read_config(JETMOE_8B, None)
    table = dict(quant.load_activation_scales(config))
    change(table)
    monkeypatch.setattr(quant, "load_activation_scales", lambda _config: table)
    with pytest.raises(ValueError, match=error):
        quant.make_quant_context(config, _weights(config))


def test_missing_checkpoint_projection_is_refused():
    config = read_config(JETMOE_8B, None)
    weights = _weights(config)
    del weights["model.layers.5.mlp.input_linear.weight"]
    with pytest.raises(ValueError, match="no model.layers.5.mlp.input_linear.weight"):
        quant.make_quant_context(config, weights)


def test_fp32_checkpoint_weight_is_refused():
    context = quant.JetMoEQuantContext({"p": 1.0})
    with pytest.raises(ValueError, match="BF16 checkpoint"):
        context.matmul(None, None, np.zeros((2, 2), np.float32))


def test_build_refuses_other_quantizations(tmp_path):
    from families.jetmoe.model import build

    request = SimpleNamespace(
        task="text_continuation",
        backend="trt",
        dynamic_kv_cache=False,
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        graph_transform=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="JetMoE requires"):
        build(request, None)


def test_calibration_names_windows_and_outliers():
    name = "model.layers.3.mlp.input_linear"
    assert calibration.projection_name(name) == name
    for other in ("lm_head", "model.layers.3.mlp", "model.layers.3.mlp.input_linear.x"):
        assert calibration.projection_name(other) is None
    batches = calibration.windows(list(range(100, 200)), 3, 8, 1)
    assert batches == [[1, *range(100, 107)], [1, *range(146, 153)], [1, *range(193, 200)]]
    with pytest.raises(ValueError, match="fewer than"):
        calibration.windows([5, 6], 1, 8, 1)
    scales = {f"model.layers.{i}.mlp.input_linear": 1.0 for i in range(5)}
    scales["model.layers.2.mlp.input_linear"] = 25.0
    marked = calibration.mark_outliers(scales)
    assert marked["model.layers.2.mlp.input_linear"] is None
    assert sum(value is None for value in marked.values()) == 1


def test_scale_file_is_sorted_json():
    path = Path(quant.__file__).parent / quant.ACTIVATION_SCALES_FILENAME
    text = path.read_text(encoding="utf-8")
    table = json.loads(text)
    assert text == json.dumps(dict(sorted(table.items())), indent=2) + "\n"


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_expert_projection_matches_the_quantized_math():
    import tensorrt as trt
    import torch

    assert torch.cuda.is_available(), "the FP8 projection test requires a CUDA GPU"
    rng = np.random.default_rng(1)
    activation = torch.tensor(rng.normal(0, 1, (16, 64)), dtype=torch.bfloat16, device="cuda")
    experts = [_bf16_bits(rng.normal(0, 0.05, (32, 64))) for _ in range(2)]
    input_scale = 4.0 / 448.0
    context = quant.JetMoEQuantContext({"p": input_scale})

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.bfloat16, tuple(activation.shape))
    shared = context.quantize_input(network, source, "p")
    for index, weight in enumerate(experts):
        product = context.matmul(network, shared, weight)
        output = network.add_cast(product, trt.float32).get_output(0)
        output.name = f"y{index}"
        network.mark_output(output)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    results = [torch.empty((16, 32), dtype=torch.float32, device="cuda") for _ in experts]
    execution.set_tensor_address("x", activation.data_ptr())
    for index, result in enumerate(results):
        execution.set_tensor_address(f"y{index}", result.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    scale = torch.tensor(input_scale, dtype=torch.bfloat16).float().item()
    quantized = (activation.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    for weight_bits, result in zip(experts, results, strict=True):
        packed, weight_scale = quant.quantize_fp8_weight(weight_bits)
        weight = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().cuda() * weight_scale
        expected = (quantized * scale) @ weight.T
        torch.testing.assert_close(result, expected, atol=4e-2, rtol=1e-2)
        exact = (
            activation.float() @ torch.from_numpy(weight_bits).view(torch.bfloat16).float().cuda().T
        )
        assert (result - exact).abs().max() > 0  # the projection really ran in FP8
