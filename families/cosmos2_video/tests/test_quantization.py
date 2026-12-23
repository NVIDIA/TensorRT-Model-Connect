# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos Predict2 FP8 quantization: weight formats, projection coverage, scales,
build options and a tiny quantized denoiser engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import CosmosTransformer3DModel  # noqa: E402

from families.cosmos2_video import calibrate_fp8_scales, model  # noqa: E402
from families.cosmos2_video import quantization as quantization_module  # noqa: E402
from families.cosmos2_video.graphs import Denoiser  # noqa: E402
from families.cosmos2_video.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    Fp8Linear,
    apply,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

_PREDICT2_2B = SimpleNamespace(
    attention_head_dim=128, num_attention_heads=16, num_layers=28, mlp_ratio=4.0
)


def _tiny_transformer(layers: int = 2) -> CosmosTransformer3DModel:
    torch.manual_seed(0)
    return (
        CosmosTransformer3DModel(
            in_channels=17,
            out_channels=16,
            num_attention_heads=2,
            attention_head_dim=64,
            num_layers=layers,
            text_embed_dim=64,
            adaln_lora_dim=32,
            max_size=(8, 32, 32),
        )
        .to(torch.bfloat16)
        .eval()
    )


def _scales(layers: int, value: float = 0.02) -> dict[str, float]:
    return dict.fromkeys(projection_names(layers), value)


def test_scale_key_and_projection_names() -> None:
    assert scale_key(_PREDICT2_2B) == "cosmos2_video-h2048-l28-i8192"
    names = projection_names(28)
    assert len(names) == 28 * len(PROJECTIONS) == len(set(names))
    assert names[0] == "transformer_blocks.0." + PROJECTIONS[0]
    assert names[-1] == "transformer_blocks.27." + PROJECTIONS[-1]


def test_fp8_weight_scale_is_amax_over_448_in_bf16() -> None:
    weight = torch.randn(64, 32) * 0.05
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == torch.float8_e4m3fn and packed.shape == weight.shape
    assert scale.dtype == torch.bfloat16
    assert float(scale) == pytest.approx(float(weight.abs().max()) / FP8_E4M3_MAX, rel=4e-3)
    restored = packed.float() * scale.float()
    assert torch.allclose(restored, weight, atol=float(scale) * 16, rtol=0.07)


@pytest.mark.parametrize("weight", [torch.zeros(4, 16), torch.full((4, 16), float("nan"))])
def test_weights_without_a_finite_amax_are_rejected(weight) -> None:
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_apply_replaces_every_listed_projection() -> None:
    transformer = _tiny_transformer()
    assert apply(transformer.transformer_blocks, _scales(2), "fp8") == len(PROJECTIONS) * 2
    modules = dict(transformer.named_modules())
    for name in projection_names(2):
        assert isinstance(modules[name], Fp8Linear), name
    # Attention, embeddings, adaptive norms and the final layer stay bf16.
    block = transformer.transformer_blocks[0]
    assert isinstance(block.attn1.to_q, torch.nn.Linear)
    assert isinstance(block.attn2.to_k, torch.nn.Linear)
    assert isinstance(block.norm1.linear_2, torch.nn.Linear)
    assert isinstance(transformer.patch_embed.proj, torch.nn.Linear)
    assert isinstance(transformer.proj_out, torch.nn.Linear)
    assert isinstance(transformer.time_embed.t_embedder.linear_1, torch.nn.Linear)


def test_missing_scale_and_unknown_format_are_errors() -> None:
    scales = _scales(2)
    del scales["transformer_blocks.1." + PROJECTIONS[-1]]
    with pytest.raises(ValueError, match="missing"):
        apply(_tiny_transformer().transformer_blocks, scales, "fp8")
    with pytest.raises(ValueError, match="must be one of"):
        apply(_tiny_transformer().transformer_blocks, _scales(2), "nvfp4")


def test_fp8_projection_tracks_the_bf16_one() -> None:
    transformer = _tiny_transformer()
    hidden = torch.randn(1, 64, 512, dtype=torch.bfloat16)
    linear = transformer.transformer_blocks[0].ff.net[2]
    with torch.no_grad():
        expected = linear(hidden).float()
        actual = Fp8Linear(linear, float(hidden.abs().max()))(hidden).float()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.998


def test_unknown_model_config_names_the_calibration_tool() -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales("cosmos2_video-h1-l1-i1")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization_module.__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    scales = table[scale_key(_PREDICT2_2B)]
    assert all(value > 0 for value in scales.values())
    assert set(scales) == set(projection_names(28))


def test_calibration_tool_prompts_and_cli(monkeypatch, tmp_path: Path) -> None:
    prompts = calibrate_fp8_scales.calibration_prompts()
    assert len(prompts) == len(set(prompts)) == 16
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: seen.setdefault("args", args)
    )
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "--model-dir", str(tmp_path), "--image-dir", str(tmp_path), "--prompts", "4"],
    )
    calibrate_fp8_scales.main()
    assert seen["args"] == (tmp_path, tmp_path, 4, None)


def test_calibration_images_are_center_cropped(tmp_path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (300, 200), (10, 20, 30)).save(tmp_path / "a.png")
    images = calibrate_fp8_scales.load_images(tmp_path, 3)
    assert len(images) == 3 and images[0].shape == (128, 128, 3)
    assert tuple(images[2][64, 64]) == (10, 20, 30)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        calibrate_fp8_scales.load_images(empty, 1)


def _request(**overrides):
    values = dict(
        dynamic_kv_cache=False,
        backend="trt",
        task="initial_image_text_to_video",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        fp32_layers=(),
        quantization=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (dict(quantization="int8"), "one video on one device"),
        (dict(quantization="nvfp4"), "one video on one device"),
        (dict(quantization="fp8", precision="fp32"), "requires bf16"),
    ],
)
def test_build_refuses_unsupported_options(overrides, message) -> None:
    with pytest.raises(NotImplementedError, match=message):
        model.build(_request(**overrides), writer=None)


def _engine(transformer, tmp_path: Path):
    trt = pytest.importorskip("tensorrt")
    denoiser = Denoiser(transformer, 32, 32, 16)
    inputs = (
        torch.randn(1, 16, 2, 4, 4),
        torch.full((1, 1, 2, 1, 1), 0.5),
        torch.randn(1, 8, 64),
        torch.zeros(1, 1, 2, 4, 4),
    )
    names = ["hidden_states", "timestep", "encoder_hidden_states", "condition_mask"]
    from families.cosmos2_video.graphs import Precision

    with torch.inference_mode():
        expected = Precision(denoiser, torch.bfloat16)(*inputs).float()
    plan = model.compile_component(
        denoiser, inputs, names, ["prediction"], dtype=torch.bfloat16, quantized=True
    )
    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    context = engine.create_execution_context()
    buffers = {name: tensor.cuda().contiguous() for name, tensor in zip(names, inputs, strict=True)}
    buffers["prediction"] = torch.empty(expected.shape, dtype=torch.float32, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["prediction"].cpu(), expected, info


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_runs_fp8_kernels(tmp_path: Path) -> None:
    transformer = _tiny_transformer()
    apply(transformer.transformer_blocks, _scales(2, 0.05), "fp8")
    actual, expected, info = _engine(transformer, tmp_path)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.99
    layers = [layer for layer in json.loads(info)["Layers"] if isinstance(layer, dict)]
    # A matrix multiply is a GEMM layer or, at this small size, a generated "Fc" kernel.
    fp8_matmuls = [
        layer
        for layer in layers
        if (layer.get("LayerType") == "gemm" or "_Fc_" in layer.get("Name", ""))
        and any(tensor.get("Datatype") == "FP8" for tensor in layer.get("Inputs", []))
    ]
    # Two blocks, two feed-forward projections each.
    assert len(fp8_matmuls) >= len(PROJECTIONS) * 2, "no FP8 matrix multiply in the plan"
