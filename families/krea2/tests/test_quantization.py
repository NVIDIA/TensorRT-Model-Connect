# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Krea 2 FP8 / NVFP4 quantization: weight formats, projection coverage, scales, tiny engines."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel  # noqa: E402

from families.krea2 import calibrate_fp8_scales, model  # noqa: E402
from families.krea2 import quantization as quantization_module  # noqa: E402
from families.krea2.networks import DenoiserOutput  # noqa: E402
from families.krea2.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    Fp8Linear,
    Nvfp4Linear,
    apply,
    dequantize_nvfp4_weight,
    load_activation_scales,
    projection_names,
    quantize_fp8_weight,
    quantize_nvfp4_weight,
    scale_key,
)

_KREA2_TURBO = SimpleNamespace(
    attention_head_dim=128,
    num_attention_heads=48,
    num_layers=28,
    intermediate_size=16384,
)


def _tiny_transformer(layers: int = 2, hidden: int = 256) -> Krea2Transformer2DModel:
    torch.manual_seed(0)
    transformer = Krea2Transformer2DModel(
        num_layers=layers,
        attention_head_dim=128,
        num_attention_heads=hidden // 128,
        num_key_value_heads=1,
        intermediate_size=4 * hidden,
        text_hidden_dim=256,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=512,
    ).to(torch.bfloat16)
    for name, parameter in transformer.named_parameters():
        if "norm" in name:  # the checkpoint keeps the RMSNorm scales in float32
            parameter.data = parameter.data.float()
    return transformer


def _scales(layers: int, value: float = 0.02) -> dict[str, float]:
    return dict.fromkeys(projection_names(layers), value)


def test_scale_key_and_projection_names() -> None:
    assert scale_key(_KREA2_TURBO) == "krea2-h6144-l28-i16384"
    names = projection_names(28)
    assert len(names) == 28 * 8 == len(set(names))
    assert names[0] == "transformer_blocks.0.attn.to_q"
    assert names[-1] == "transformer_blocks.27.ff.down"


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
    assert block_scale.dtype == torch.float8_e4m3fn and block_scale.shape == (1, 1)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten().tolist()
    # 0.5 -> 1, -6 -> 8|7; ties: 0.25 -> 0, 0.75 -> 2, 1.25 -> 2, 1.75 -> 4, 2.5 -> 4, 3.5 -> 6, 5 -> 6
    assert codes[:10] == [1, 15, 0, 2, 2, 4, 4, 6, 6, 7]


def test_nvfp4_round_trip_error_is_bounded_per_block() -> None:
    weight = torch.randn(32, 128) * 0.03
    weight[3, 16:32] = 0  # an all-zero block
    packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
    assert packed.shape == (32, 64) and block_scale.shape == (32, 8)
    restored = dequantize_nvfp4_weight(packed, block_scale, global_scale)
    step = (block_scale.float() * global_scale.float()).repeat_interleave(16, dim=1)
    # Half the widest gap of the e2m1 grid (2, between 4 and 6) times the block scale,
    # plus the e4m3 rounding of the block scale itself.
    assert torch.all((restored - weight).abs() <= step * 1.0 + 1e-6)
    assert torch.all(restored[3, 16:32] == 0)


def test_nvfp4_needs_input_width_divisible_by_16() -> None:
    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_nvfp4_weight(torch.ones(4, 24))


@pytest.mark.parametrize(("quantization", "expected"), [("fp8", (16, 0)), ("nvfp4", (10, 6))])
def test_apply_replaces_every_block_projection(quantization, expected) -> None:
    transformer = _tiny_transformer()
    counts = apply(transformer.transformer_blocks, _scales(2), quantization)
    assert (counts["fp8"], counts["nvfp4"]) == expected
    modules = dict(transformer.named_modules())
    for name in projection_names(2):
        fp4 = quantization == "nvfp4" and name.split(".", 2)[2].startswith("ff.")
        assert isinstance(modules[name], Nvfp4Linear if fp4 else Fp8Linear), name
    # Conditioning, text fusion and the final layer stay BF16.
    assert isinstance(transformer.time_mod_proj, torch.nn.Linear)
    assert isinstance(transformer.final_layer.linear, torch.nn.Linear)
    assert isinstance(transformer.text_fusion.refiner_blocks[0].attn.to_q, torch.nn.Linear)


def test_nvfp4_list_selects_the_fp4_projections(monkeypatch) -> None:
    monkeypatch.setattr(quantization_module, "NVFP4_PROJECTIONS", PROJECTIONS)
    transformer = _tiny_transformer()
    counts = apply(transformer.transformer_blocks, _scales(2), "nvfp4")
    assert counts == {"fp8": 0, "nvfp4": 16}
    assert isinstance(transformer.transformer_blocks[0].attn.to_q, Nvfp4Linear)


def test_missing_scale_and_unknown_format_are_errors() -> None:
    scales = _scales(2)
    del scales["transformer_blocks.1.ff.down"]
    with pytest.raises(ValueError, match="missing"):
        apply(_tiny_transformer().transformer_blocks, scales, "fp8")
    with pytest.raises(ValueError, match="must be one of"):
        apply(_tiny_transformer().transformer_blocks, _scales(2), "int8")


def test_quantized_projections_track_the_bf16_ones() -> None:
    transformer = _tiny_transformer()
    hidden = torch.randn(1, 64, 256, dtype=torch.bfloat16)
    linear = transformer.transformer_blocks[0].attn.to_q
    amax = float(hidden.abs().max())
    for kind, minimum in ((Fp8Linear, 0.998), (Nvfp4Linear, 0.98)):
        with torch.no_grad():
            expected = linear(hidden).float()
            actual = kind(linear, amax)(hidden).float()
        cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        assert float(cosine) > minimum, kind.__name__


def test_unknown_model_config_names_the_calibration_tool() -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales("krea2-h1-l1-i1")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization_module.__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    scales = table[scale_key(_KREA2_TURBO)]
    assert set(scales) == set(projection_names(28))
    assert all(value > 0 for value in scales.values())
    # Projections that read the same input share one scale (q, k, v, gate; ff gate, up).
    for block in range(28):
        prefix = f"transformer_blocks.{block}."
        assert len({scales[prefix + name] for name in PROJECTIONS[:4]}) == 1
        assert scales[prefix + "ff.gate"] == scales[prefix + "ff.up"]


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


@pytest.mark.parametrize("quantization", ["int8", "fp8_block"])
def test_build_refuses_other_quantization_formats(tmp_path: Path, quantization) -> None:
    request = SimpleNamespace(
        task="text_to_image",
        backend="trt",
        precision="bf16",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=quantization,
        fp32_layers=(),
        video_num_frames=None,
        mtp_seq_len=None,
    )
    with pytest.raises(ValueError, match="quantization fp8, nvfp4 or none"):
        model.build(request, writer=None)


def _engine(transformer, quantization: str, tmp_path: Path):
    trt = pytest.importorskip("tensorrt")
    from families.krea2 import model as family

    text, image = 64, 256
    core = DenoiserOutput(transformer, text).eval()
    inputs = (
        torch.randn(1, text + image, 256, dtype=torch.bfloat16),
        torch.randn(1, 1, 256, dtype=torch.bfloat16),
        torch.randn(1, 1, 6 * 256, dtype=torch.bfloat16) * 0.1,
        torch.ones(1, 1, 1, text + image, dtype=torch.int32),
        torch.ones(text + image, 128),
        torch.zeros(text + image, 128),
    )
    with torch.inference_mode():
        expected = core(*inputs).float()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    plans = {}

    class Writer:
        def open_section(self, name):
            import contextlib
            import io

            @contextlib.contextmanager
            def section():
                buffer = io.BytesIO()
                yield buffer
                plans[name] = buffer.getvalue()

            return section()

    names = ["hidden", "time_embedding", "modulation", "attention_mask", "cos", "sin"]
    family._write_engine(
        builder,
        logger,
        core,
        inputs,
        names,
        ["velocity"],
        "core",
        Writer(),
        tmp_path,
        dynamo=True,
        quantized=True,
    )
    engine = trt.Runtime(logger).deserialize_cuda_engine(plans["core.plan"])
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    context = engine.create_execution_context()
    buffers = {name: tensor.cuda().contiguous() for name, tensor in zip(names, inputs, strict=True)}
    buffers["velocity"] = torch.empty(expected.shape, dtype=torch.bfloat16, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["velocity"].float().cpu(), expected, info


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_tiny_quantized_engine_runs_fp8_and_fp4_kernels(tmp_path: Path, quantization) -> None:
    if quantization == "nvfp4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 needs a Blackwell GPU")
    transformer = _tiny_transformer()
    apply(transformer.transformer_blocks, _scales(2, 0.05), quantization)
    actual, expected, info = _engine(transformer, quantization, tmp_path)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cosine) > 0.999
    pattern = r"gemm_e4m3_e4m3" if quantization == "fp8" else r"block_scaled_ue4m3xe2m1"
    assert re.search(pattern, info), f"no {quantization} GEMM kernel in the plan"
