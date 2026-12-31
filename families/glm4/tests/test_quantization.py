# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.glm4 import calibrate_scales, quantization
from families.glm4.config import Glm4Config

BF16 = np.dtype(ml_dtypes.bfloat16)
LAYERS = 61


def config(layers: int = LAYERS) -> Glm4Config:
    return Glm4Config(
        vocab_size=151552,
        hidden_size=6144,
        intermediate_size=23040,
        num_hidden_layers=layers,
        num_attention_heads=48,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=64,
        eos_token_ids=(151329,),
    )


def committed() -> dict:
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def entry() -> dict:
    return committed()[quantization.scale_key(config())]


def test_scale_file_covers_every_projection_of_the_calibrated_checkpoint():
    table = committed()
    assert list(table) == [quantization.scale_key(config())] == ["glm4-h6144-l61-i23040"]
    scales = entry()["scales"]
    names = {f"layer.{i}.{stem}" for i in range(LAYERS) for _, stem in quantization.PROJECTIONS}
    assert set(scales) == names
    assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values())
    assert sum(v is None for v in scales.values()) <= 4


def test_recipe_quantizes_every_calibrated_projection():
    scales = entry()["scales"]
    norm = np.asarray(entry()["final_norm_head"], np.float32)
    recipe = quantization.build_quantization(config(), norm, "fp8")
    quantized = {k for k, v in scales.items() if v is not None}
    assert set(recipe.input_scales) == quantized
    for name in ("int8", "nvfp4"):
        with pytest.raises(ValueError, match="none or fp8"):
            quantization.build_quantization(config(), norm, name)


def test_other_checkpoint_or_config_is_refused():
    norm = np.ones(8, np.float32)
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.build_quantization(config(), norm, "fp8")
    with pytest.raises(NotImplementedError, match="glm4-h6144-l2-i23040"):
        quantization.build_quantization(config(2), norm, "fp8")


def test_invalid_or_missing_scale_is_refused(monkeypatch):
    scales = dict(entry()["scales"])
    scales["layer.0.q_proj"] = -1.0
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *args: scales)
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.build_quantization(config(), np.zeros(8), "fp8")
    del scales["layer.0.q_proj"]
    with pytest.raises(ValueError, match="no entry for layer.0.q_proj"):
        quantization.build_quantization(config(), np.zeros(8), "fp8")


def test_fp8_weight_from_bf16_bytes():
    import torch

    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 64)).astype(BF16)
    packed, scale = quantization.quantize_fp8_weight(weight)
    reference = weight.astype(np.float32)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(reference).max() / 448)
    values = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    np.testing.assert_allclose(values, reference, rtol=0.07, atol=scale)
    _, zero = quantization.quantize_fp8_weight(np.zeros((4, 4), BF16))
    assert zero == quantization.WEIGHT_SCALE_FLOOR


def test_calibration_names_and_outliers():
    name = "model.layers.7.mlp.gate_up_proj"
    assert calibrate_scales.projection_name(name) == "layer.7.gate_up_proj"
    assert calibrate_scales.projection_name("model.layers.7.self_attn.o_proj") == "layer.7.o_proj"
    assert calibrate_scales.projection_name("model.embed_tokens") is None
    assert calibrate_scales.projection_name(name + ".lora") is None
    scales = {f"layer.{i}.down_proj": 1.0 for i in range(5)}
    scales["layer.4.down_proj"] = 25.0
    for _, stem in quantization.PROJECTIONS[:-1]:
        scales[f"layer.0.{stem}"] = 1.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.4.down_proj"] is None and kept["layer.3.down_proj"] == 1.0
    assert calibrate_scales.sample_text(None, {"text": "abc"}) == "abc"


@pytest.mark.trt
def test_fp8_projection_matches_bf16_matmul_on_gpu():
    import tensorrt as trt
    import torch

    from families.glm4.graph import _Network

    assert torch.cuda.is_available()
    rng = np.random.default_rng(2)
    rows, width, out = 64, 128, 96
    weight = (rng.standard_normal((out, width)) * 0.05).astype(BF16)
    x = torch.from_numpy(rng.standard_normal((rows, width)).astype(np.float32))
    amax = float(x.abs().max())
    context = quantization.QuantContext({"layer.0.down_proj": amax / 448})
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    context.configure(builder_config)
    source = network.add_input("input", trt.bfloat16, (rows, width))
    graph = _Network(network, context)
    result = graph.linear(source, weight, "layer.0.down_proj")
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, builder_config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in layers.upper()
    run = engine.create_execution_context()
    source_values = x.to(torch.bfloat16).cuda()
    output = torch.empty((rows, out), dtype=torch.bfloat16, device="cuda")
    assert run.set_tensor_address("input", source_values.data_ptr())
    assert run.set_tensor_address("output", output.data_ptr())
    assert run.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = source_values.float() @ torch.from_numpy(weight.astype(np.float32)).cuda().T
    error = (output.float() - expected).norm() / expected.norm()
    assert float(error) < 0.05
