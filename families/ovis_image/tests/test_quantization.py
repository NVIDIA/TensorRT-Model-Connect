# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ovis-Image FP8 / NVFP4 quantization: weight formats, projection coverage, scales, tiny engines."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import OvisImageTransformer2DModel  # noqa: E402
from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.ovis_image import calibrate_fp8_scales, graph, model  # noqa: E402
from families.ovis_image import quantization as quantization_module  # noqa: E402
from families.ovis_image.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    Fp8Linear,
    Nvfp4Linear,
    SplitProjection,
    apply,
    dequantize_nvfp4_weight,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    quantize_nvfp4_weight,
    scale_key,
)

_OVIS_IMAGE_7B = SimpleNamespace(
    attention_head_dim=128, num_attention_heads=24, num_layers=6, num_single_layers=27
)


def _tiny_transformer() -> OvisImageTransformer2DModel:
    torch.manual_seed(0)
    return (
        OvisImageTransformer2DModel(
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=32,
            num_attention_heads=4,
            joint_attention_dim=64,
            axes_dims_rope=(8, 12, 12),
        )
        .to(torch.bfloat16)
        .eval()
    )


def _scales(value: float = 0.02) -> dict[str, float]:
    return dict.fromkeys(projection_names(2, 2), value)


def test_scale_key_and_projection_names() -> None:
    assert scale_key(_OVIS_IMAGE_7B) == "ovis_image-h3072-d6-s27"
    names = projection_names(6, 27)
    assert len(names) == 6 * 10 + 27 * 5 == len(set(names))
    assert names[0] == "transformer_blocks.0.attn.to_q"
    assert names[-1] == "single_transformer_blocks.26.proj_out.mlp"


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
    with pytest.raises(ValueError, match="amax"):
        quantize_nvfp4_weight(weight)


def test_nvfp4_packs_low_nibble_first_and_rounds_ties_to_even() -> None:
    # amax 5.25: global scale 5.25 / 2688 = 2**-9 and block scale 448 are exact, so the
    # quantization step is 448 * 2**-9 = 0.875 and the row holds e2m1 values times 0.875.
    values = [0.5, -6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 0, 0, 0, 0, 0, 0]
    row = torch.tensor(values) * 0.875
    packed, block_scale, global_scale = quantize_nvfp4_weight(row[None])
    assert float(global_scale) == 2**-9 and float(block_scale.float()) == 448
    assert packed.dtype == torch.uint8 and packed.shape == (1, 8)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten().tolist()
    assert codes[:10] == [1, 15, 0, 2, 2, 4, 4, 6, 6, 7]


def test_nvfp4_round_trip_error_is_bounded_per_block() -> None:
    weight = torch.randn(32, 128) * 0.03
    weight[3, 16:32] = 0  # an all-zero block
    packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
    assert packed.shape == (32, 64) and block_scale.shape == (32, 8)
    restored = dequantize_nvfp4_weight(packed, block_scale, global_scale)
    step = (block_scale.float() * global_scale.float()).repeat_interleave(16, dim=1)
    assert torch.all((restored - weight).abs() <= step * 1.0 + 1e-6)
    assert torch.all(restored[3, 16:32] == 0)


def test_nvfp4_needs_input_width_divisible_by_16() -> None:
    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_nvfp4_weight(torch.ones(4, 24))


@pytest.mark.parametrize(("quantization", "expected"), [("fp8", (30, 0)), ("nvfp4", (28, 2))])
def test_apply_replaces_every_recipe_projection(quantization, expected) -> None:
    transformer = _tiny_transformer()
    counts = apply(transformer, _scales(), quantization)
    assert (counts["fp8"], counts["nvfp4"], counts["bf16"]) == (*expected, 0)
    double = transformer.transformer_blocks[0]
    for module in (double.attn.to_q, double.attn.add_v_proj, double.ff.net[2]):
        assert isinstance(module, Fp8Linear)
    assert isinstance(double.ff_context.net[0].proj, Fp8Linear)
    single = transformer.single_transformer_blocks[1]
    assert isinstance(single.proj_mlp, Nvfp4Linear if quantization == "nvfp4" else Fp8Linear)
    assert isinstance(single.proj_out, SplitProjection)
    assert isinstance(single.proj_out.mlp, Fp8Linear)
    # Attention outputs, embedders, adaptive norms and the final layer stay BF16.
    for module in (
        double.attn.to_out[0],
        double.attn.to_add_out,
        double.norm1.linear,
        single.proj_out.attention,
        transformer.x_embedder,
        transformer.context_embedder,
        transformer.proj_out,
    ):
        assert type(module) is torch.nn.Linear


def test_null_scale_keeps_a_projection_bf16() -> None:
    transformer = _tiny_transformer()
    scales = _scales()
    scales["transformer_blocks.1.ff.net.2"] = None
    counts = apply(transformer, scales, "fp8")
    assert counts == {"fp8": 29, "nvfp4": 0, "bf16": 1}
    assert type(transformer.transformer_blocks[1].ff.net[2]) is torch.nn.Linear


def test_missing_scale_and_unknown_format_are_errors() -> None:
    scales = _scales()
    del scales["single_transformer_blocks.1.proj_out.mlp"]
    with pytest.raises(ValueError, match="missing"):
        apply(_tiny_transformer(), scales, "fp8")
    with pytest.raises(ValueError, match="must be one of"):
        apply(_tiny_transformer(), _scales(), "int8")


def test_quantized_projections_track_the_bf16_ones() -> None:
    transformer = _tiny_transformer()
    block = transformer.single_transformer_blocks[0]
    hidden = torch.randn(1, 64, block.proj_out.in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = block.proj_out(hidden).float()
        width = block.proj_out.in_features - block.mlp_hidden_dim
        amax = float(hidden[..., width:].abs().max())
        for kind, minimum in ((Fp8Linear, 0.998), (Nvfp4Linear, 0.98)):
            mlp = kind(block.proj_out.weight[:, width:], block.proj_out.bias, amax)
            actual = SplitProjection(block.proj_out, width, mlp)(hidden).float()
            cosine = torch.nn.functional.cosine_similarity(
                actual.flatten(), expected.flatten(), dim=0
            )
            assert float(cosine) > minimum, kind.__name__


def test_unknown_model_config_names_the_calibration_tool() -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales("ovis_image-h1-d1-s1")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization_module.__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    scales = table[scale_key(_OVIS_IMAGE_7B)]
    assert set(scales) == set(projection_names(6, 27))
    assert all(value is None or value > 0 for value in scales.values())
    # Projections that read the same input share one scale.
    for block in range(6):
        prefix = f"transformer_blocks.{block}.attn."
        assert len({scales[prefix + name] for name in ("to_q", "to_k", "to_v")}) == 1
        assert len({scales[prefix + name] for name in ("add_q_proj", "add_k_proj")}) == 1
    for block in range(27):
        prefix = f"single_transformer_blocks.{block}."
        assert scales[prefix + "attn.to_q"] == scales[prefix + "proj_mlp"]


def test_calibration_tool_prompts_and_cli(monkeypatch, tmp_path: Path) -> None:
    prompts = calibrate_fp8_scales.calibration_prompts()
    assert len(prompts) == len(set(prompts)) == 128
    seen = {}
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: seen.setdefault("args", args)
    )
    monkeypatch.setattr("sys.argv", ["calibrate", "--model-dir", str(tmp_path), "--prompts", "4"])
    calibrate_fp8_scales.main()
    assert seen["args"] == (tmp_path, 4, None)


@pytest.mark.parametrize(
    ("precision", "quantization"), [("bf16", "int8"), ("bf16", "fp8_block"), ("fp32", "fp8")]
)
def test_build_refuses_other_quantized_builds(tmp_path: Path, precision, quantization) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="ovis_image",
        task="text_to_image",
        precision="bf16",
    )
    with pytest.raises(NotImplementedError, match="quantiz"):
        model.build(replace(request, precision=precision, quantization=quantization), None)


@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_quantized_builds_pass_validation(tmp_path: Path, quantization) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="ovis_image",
        task="text_to_image",
        precision="bf16",
        quantization=quantization,
    )
    # Validation passes; the build then stops at the missing pipeline index.
    with pytest.raises(FileNotFoundError):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_tiny_quantized_denoiser_runs_fp8_and_fp4_kernels(tmp_path: Path, quantization) -> None:
    trt = pytest.importorskip("tensorrt")
    if quantization == "nvfp4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 needs a Blackwell GPU")
    transformer = _tiny_transformer()
    apply(transformer, _scales(0.05), quantization)
    module = graph.Precision(graph.DenoisingGraph(transformer), torch.bfloat16).eval()
    torch.manual_seed(1)
    inputs = (torch.randn(1, 16, 64, 64), torch.randn(1, 256, 64), torch.tensor([0.5]))
    with torch.inference_mode():
        expected = module(*inputs)
    names = ("sample", "conditioning", "timestep")
    plan = graph.export_plan(
        module,
        inputs,
        names,
        "prediction",
        tmp_path,
        translations=quantization_module.onnx_translations(),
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
    actual = buffers["prediction"].cpu()
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.99
    # The fused plan of the tiny model names no kernels; its tensors carry the 8- and 4-bit types.
    datatypes = set(re.findall(r'"Datatype": "([^"]+)"', info))
    assert "FP8" in datatypes
    assert ("FP4E2M1" in datatypes) == (quantization == "nvfp4")
