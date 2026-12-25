# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EasyAnimate FP8 / NVFP4 quantization: scales, weight formats, projection coverage, tiny engines."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import EasyAnimateTransformer3DModel  # noqa: E402

from families.easyanimate import calibrate_fp8_scales, graph  # noqa: E402
from families.easyanimate.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    NVFP4_PROJECTIONS,
    PROJECTIONS,
    Fp8Linear,
    Nvfp4Linear,
    apply,
    bf16_scale,
    dequantize_nvfp4_weight,
    fake_quantize,
    load_activation_scales,
    nvfp4_matmuls,
    onnx_scope,
    projection_names,
    quantize_nvfp4_weight,
    rewrite_nvfp4,
    scale_key,
)

_PUBLISHED = SimpleNamespace(
    attention_head_dim=64, num_attention_heads=48, num_layers=48, text_embed_dim=3584
)


def _tiny_transformer(layers: int = 2) -> EasyAnimateTransformer3DModel:
    torch.manual_seed(0)
    return (
        EasyAnimateTransformer3DModel(
            num_attention_heads=4,
            attention_head_dim=64,
            in_channels=16,
            out_channels=16,
            patch_size=2,
            num_layers=layers,
            mmdit_layers=layers,
            time_embed_dim=64,
            text_embed_dim=64,
            sample_width=32,
            sample_height=32,
        )
        .to(torch.bfloat16)
        .eval()
    )


def test_scale_file_covers_every_projection_of_the_published_model():
    key = scale_key(_PUBLISHED)
    assert key == "easyanimate-h3072-l48-t3584"
    scales = load_activation_scales(key)
    names = projection_names(48)
    assert len(names) == 48 * len(PROJECTIONS) == len(scales)
    assert set(scales) == set(names)
    assert all(0 < value < 1e4 / FP8_E4M3_MAX for value in scales.values())


def test_unknown_model_config_asks_for_calibration(tmp_path):
    path = tmp_path / ACTIVATION_SCALES_FILENAME
    path.write_text(json.dumps({"other": {}}))
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales("easyanimate-h1-l1-t1", path)


def test_bf16_scales_round_up():
    for value in (1.0, 3.3e-5, 0.0123, 7.77):
        rounded = bf16_scale(value)
        assert rounded >= value
        assert torch.tensor(rounded, dtype=torch.bfloat16).item() == rounded


def test_fp8_linear_matches_its_fake_quantized_reference():
    torch.manual_seed(1)
    linear = torch.nn.Linear(64, 32).to(torch.bfloat16)
    hidden = (torch.randn(2, 5, 64) * 3).to(torch.bfloat16)
    quantized = Fp8Linear(linear, float(hidden.abs().max()))
    assert quantized.weight.shape == (64, 32)
    assert quantized.weight_scale == bf16_scale(float(linear.weight.float().abs().max()) / 448)
    expected = (
        fake_quantize(hidden, quantized.input_scale).float()
        @ fake_quantize(quantized.weight, quantized.weight_scale).float()
        + linear.bias.float()
    )
    torch.testing.assert_close(quantized(hidden).float(), expected, atol=0.05, rtol=0.02)
    reference = linear(hidden).float()
    assert (quantized(hidden).float() - reference).norm() / reference.norm() < 0.08


def test_nvfp4_weight_round_trip_and_layout():
    torch.manual_seed(2)
    weight = torch.randn(8, 64)
    weight[3, 16:32] = 0
    packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
    assert packed.shape == (8, 32) and packed.dtype == torch.uint8
    assert block_scale.shape == (8, 4) and block_scale.dtype == torch.float8_e4m3fn
    assert global_scale == pytest.approx(float(weight.abs().max()) / (6 * 448), rel=1e-6)
    restored = dequantize_nvfp4_weight(packed, block_scale, global_scale)
    assert torch.all(restored[3, 16:32] == 0)
    # Half of the largest e2m1 gap (2, between 4 and 6) times the block scale.
    step = (block_scale.float() * global_scale).repeat_interleave(16, dim=1)
    assert torch.all((restored - weight).abs() <= step + 1e-6)
    with pytest.raises(ValueError, match="divisible"):
        quantize_nvfp4_weight(torch.randn(4, 24))
    with pytest.raises(ValueError, match="amax"):
        quantize_nvfp4_weight(torch.zeros(4, 16))


def test_apply_replaces_exactly_the_listed_projections():
    transformer = _tiny_transformer()
    names = projection_names(2)
    counts = apply(transformer, dict.fromkeys(names, 0.01))
    assert counts == {"fp8": len(names), "nvfp4": 0}
    modules = dict(transformer.named_modules())
    assert all(isinstance(modules[name], Fp8Linear) for name in names)
    assert isinstance(modules["transformer_blocks.0.norm1.linear"], torch.nn.Linear)
    assert isinstance(modules["transformer_blocks.0.attn1.to_out.0"], torch.nn.Linear)

    transformer = _tiny_transformer()
    counts = apply(transformer, dict.fromkeys(names, 0.01), quantization="nvfp4")
    feed_forward = [name for name in names if name.split(".", 2)[2] in NVFP4_PROJECTIONS]
    assert counts == {"fp8": len(names) - len(feed_forward), "nvfp4": len(feed_forward)}
    modules = dict(transformer.named_modules())
    assert all(isinstance(modules[name], Nvfp4Linear) for name in feed_forward)
    assert isinstance(modules["transformer_blocks.1.attn1.add_v_proj"], Fp8Linear)
    assert set(nvfp4_matmuls(transformer, "/model")) == {
        f"/model/transformer_blocks.{block}/{onnx_scope(name)}/MatMul"
        for block in range(2)
        for name in NVFP4_PROJECTIONS
        if block == 0 or not name.startswith("txt_ff.")
    }


def test_apply_refuses_missing_scales_and_non_bf16_weights():
    names = projection_names(2)
    with pytest.raises(ValueError, match="missing"):
        apply(_tiny_transformer(), dict.fromkeys(names[1:], 0.01))
    with pytest.raises(ValueError, match="BF16"):
        apply(_tiny_transformer().float(), dict.fromkeys(names, 0.01))
    with pytest.raises(ValueError, match="quantization"):
        apply(_tiny_transformer(), dict.fromkeys(names, 0.01), quantization="int8")


def test_onnx_scope_follows_torchscript_module_names():
    assert onnx_scope("ff.net.0.proj") == "ff/net.0/proj"
    assert onnx_scope("txt_ff.net.2") == "txt_ff/net.2"


def test_calibration_prompts_are_fixed_and_unique():
    prompts = calibrate_fp8_scales.calibration_prompts()
    assert len(prompts) == 32 == len(set(prompts))
    assert any(ord(character) > 0x4E00 for character in prompts[-1])


@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_tiny_quantized_denoiser_engine_matches_pytorch(quantization, tmp_path):
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.fail("the quantized engine test needs a GPU")
    if quantization == "nvfp4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.fail("NVFP4 needs a Blackwell GPU")
    transformer = _tiny_transformer()
    apply(transformer, dict.fromkeys(projection_names(2), 4.0 / 448), quantization=quantization)
    denoiser = graph.DenoisingGraph(transformer)
    generator = torch.Generator().manual_seed(3)
    inputs = (
        torch.randn(1, 16, 3, 32, 32, generator=generator),
        torch.randn(1, 256, 64, generator=generator),
        torch.full((1,), 500.0),
    )
    with torch.inference_mode():
        expected = denoiser(*inputs).float()
    matmuls = nvfp4_matmuls(transformer, "/model")
    plan = graph.export_plan(
        denoiser,
        inputs,
        ("sample", "conditioning", "timestep"),
        "prediction",
        tmp_path,
        quantized=True,
        edit=lambda network: rewrite_nvfp4(network, matmuls),
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    buffers = {
        name: value.cuda().contiguous()
        for name, value in zip(("sample", "conditioning", "timestep"), inputs)
    }
    buffers["prediction"] = torch.empty(1, 16, 3, 32, 32, device="cuda")
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = buffers["prediction"].cpu()
    assert torch.isfinite(actual).all()
    assert (actual - expected).norm() / expected.norm() < 0.05
    layers = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )["Layers"]
    assert layers and isinstance(layers[0], dict)
