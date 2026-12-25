# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the AFMoE feed-forward blocks."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.afmoe import calibrate_scales, quantization
from families.afmoe.config import AfmoeConfig

SCALES = json.loads(
    (Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME).read_text()
)
TRINITY_MINI = SimpleNamespace(
    hidden_size=2048,
    num_hidden_layers=32,
    num_dense_layers=2,
    num_experts=128,
    moe_intermediate_size=1024,
)
KEY = "afmoe-h2048-l32-e128-i1024"


def _tiny(**overrides):
    values = {
        "model_type": "afmoe",
        "num_hidden_layers": 2,
        "num_dense_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "num_shared_experts": 1,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "vocab_size": 64,
    }
    values.update(overrides)
    return AfmoeConfig.from_mapping(values)


def _norm(head=None):
    norm = np.ones(2048, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_recipe_quantizes_every_feed_forward_projection_and_nothing_else():
    keys = quantization.quantized_keys(_tiny())
    assert keys == [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
        "model.layers.1.mlp.experts.gate_proj.weight",
        "model.layers.1.mlp.experts.up_proj.weight",
        "model.layers.1.mlp.experts.down_proj.weight",
    ]
    # The gate and up projections share one input scale.
    assert quantization.scale_names(_tiny()) == [
        "model.layers.0.mlp.down",
        "model.layers.0.mlp.in",
        "model.layers.1.mlp.experts.down",
        "model.layers.1.mlp.experts.in",
        "model.layers.1.mlp.shared_experts.down",
        "model.layers.1.mlp.shared_experts.in",
    ]


def test_committed_scales_cover_trinity_mini():
    scales = quantization.load_activation_scales(TRINITY_MINI, _norm())
    assert sorted(scales) == quantization.scale_names(TRINITY_MINI)
    assert len(scales) == 2 * 2 + 30 * 2 * 2
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_checkpoint_raises():
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.load_activation_scales(TRINITY_MINI, _norm([0.0] * 8))
    other = SimpleNamespace(**{**vars(TRINITY_MINI), "num_hidden_layers": 16})
    with pytest.raises(NotImplementedError, match="afmoe-h2048-l16"):
        quantization.load_activation_scales(other, _norm())


def test_invalid_scale_is_rejected(monkeypatch):
    table = json.loads(json.dumps(SCALES))
    table[KEY]["scales"]["model.layers.5.mlp.experts.down"] = None
    monkeypatch.setattr(quantization.json, "loads", lambda _text: table)
    with pytest.raises(ValueError, match="layers.5.mlp.experts.down"):
        quantization.load_activation_scales(TRINITY_MINI, _norm())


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
    names = [
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.shared_experts.gate_proj",
        "model.layers.1.mlp.shared_experts.down_proj",
        "model.layers.1.mlp.experts.0.gate_proj",
        "model.layers.1.mlp.experts.3.down_proj",
        "model.layers.1.self_attn.gate_proj",
        "model.layers.1.mlp.router.gate",
    ]
    mapped = {calibrate_scales.scale_name(name) for name in names} - {None}
    assert sorted(mapped) == quantization.scale_names(_tiny())
    assert calibrate_scales.scale_name("model.layers.1.self_attn.gate_proj") is None
    assert calibrate_scales.scale_name("model.layers.0.mlp.up_proj") is None


def _write_checkpoint(root: Path, quant_config: dict | None = None):
    root.mkdir()
    config = {"model_type": "afmoe", "architectures": ["AfmoeForCausalLM"]}
    if quant_config is not None:
        config["quantization_config"] = quant_config
        (root / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": quant_config["quant_algo"]}})
        )
    (root / "config.json").write_text(json.dumps(config))
    return root


@pytest.mark.parametrize(
    ("checkpoint", "quantization_name", "message"),
    [
        ("NVFP4", "fp8", "already quantized"),
        ("FP8", "fp8", "already quantized"),
        ("FP8", None, "already quantized"),
        (None, "nvfp4", "quantization none or fp8"),
        (None, "int4", "quantization none or fp8"),
    ],
)
def test_build_rejects_a_checkpoint_that_does_not_match_the_quantization(
    tmp_path, checkpoint, quantization_name, message
):
    from families.afmoe.model import build

    quant_config = None if checkpoint is None else {"quant_algo": checkpoint}
    root = _write_checkpoint(tmp_path / "model", quant_config)
    request = SimpleNamespace(
        task="text_continuation",
        backend="trt",
        precision="bf16",
        quantization=quantization_name,
        dynamic_kv_cache=False,
        max_prefill_tokens=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        fp32_layers=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir=root,
        max_sequence_length=16,
    )
    with pytest.raises(ValueError, match=message):
        build(request, writer=None)


def _engine_product(context, x, weight, key):
    """Run ``context.matmul`` on ``x`` in a tiny strongly typed engine; float32 result."""
    import tensorrt as trt
    import torch

    from families.afmoe.graph import _Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(network, trt.bfloat16, context)
    operand = network.add_input("x", trt.bfloat16, tuple(x.shape))
    output = graph.cast(graph.product(operand, {key: weight}, key), trt.float32)
    output.name = "result"
    network.mark_output(output)
    config = builder.create_builder_config()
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
def test_fp8_expert_product_applies_each_experts_weight_scale():
    import ml_dtypes

    _require_gpu(9)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 5, 64)).astype(np.float32)
    magnitudes = np.array([1e-3, 1.0, 30.0], np.float32)[:, None, None]
    weight = (rng.standard_normal((3, 32, 64)) * magnitudes).astype(ml_dtypes.bfloat16)
    key = "model.layers.1.mlp.experts.gate_proj.weight"
    amax = float(np.abs(x).max())
    context = quantization.QuantContext(
        {"model.layers.1.mlp.experts.in": amax / 448, "model.layers.0.mlp.in": amax / 448}
    )
    actual, rounded = _engine_product(context, x, weight, key)
    expected = rounded @ np.swapaxes(weight.astype(np.float32), 1, 2)
    assert actual.shape == (3, 5, 32)
    for expert in range(3):
        assert _cosine(actual[expert], expected[expert]) > 0.998
        ratio = np.linalg.norm(actual[expert]) / np.linalg.norm(expected[expert])
        assert ratio == pytest.approx(1.0, abs=0.03)

    dense = weight[2]
    actual, rounded = _engine_product(context, x[0], dense, "model.layers.0.mlp.gate_proj.weight")
    assert actual.shape == (5, 32)
    assert _cosine(actual, rounded @ dense.astype(np.float32).T) > 0.998
