# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marigold FP8 self-quantization: the recipe, weight scales, the scale table, the tool, the build."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

from .. import calibrate_fp8_scales
from .. import quantization as quantization_module
from ..quantization import (
    ACTIVATION_SCALES_FILENAME,
    SCALE_KEY,
    UNetQuantContext,
    configure_build,
    is_quantized,
    quantize_fp8_weight,
    quantized_names,
    unet_quant_context,
)


def _is_excluded(name: str) -> bool:
    """The exclusion list, written out independently of the module's regexes."""
    return (
        name in ("conv_in", "conv_out")
        or name.startswith("time_embedding.")
        or name.endswith((".conv_shortcut", ".time_emb_proj", ".attn2.to_k", ".attn2.to_v"))
        or (".resnets." in name and name.endswith(".conv2"))
    )


def _checkpoint_ranks() -> dict[str, np.ndarray]:
    """Zero-size arrays with the rank of every weight of the Marigold UNet (diffusers names)."""
    from diffusers import UNet2DConditionModel

    from ..model import _UNET_CONFIG, _weight_shapes

    return {name: np.zeros((0,) * len(shape)) for name, shape in _weight_shapes(UNet2DConditionModel, _UNET_CONFIG).items()}


def test_recipe_selects_every_conv_and_linear_outside_the_exclusions():
    weights = _checkpoint_ranks()
    layers = {key[: -len(".weight")] for key, value in weights.items() if key.endswith(".weight") and value.ndim in (2, 4)}
    expected = sorted(name for name in layers if not _is_excluded(name))
    assert quantized_names(weights) == expected
    # 3x3 resnet conv1, down/up sampling convs, attention and feed-forward linears.
    assert "down_blocks.0.resnets.0.conv1" in expected
    assert "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0" in expected
    assert "mid_block.attentions.0.transformer_blocks.0.attn2.to_q" in expected
    assert not is_quantized("down_blocks.0.resnets.0.norm1", 1)
    assert not is_quantized("conv_in", 4)


def test_committed_scales_cover_exactly_the_quantized_layers():
    table = json.loads((Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {SCALE_KEY}
    scales = table[SCALE_KEY]
    assert sorted(scales) == quantized_names(_checkpoint_ranks())
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_fp8_weight_round_trip_and_scale():
    rng = np.random.default_rng(0)
    weight = rng.normal(0, 0.05, (32, 16, 3, 3)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the relative error is at most 2^-4 above the subnormal range.
    large = np.abs(weight) > 2**-6 * 448.0 * scale
    assert np.all(np.abs(restored - weight)[large] <= np.abs(weight)[large] / 16 + 1e-12)
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max())


def test_all_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def _context_with(monkeypatch, scales):
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key=SCALE_KEY: scales)
    return unet_quant_context(_checkpoint_ranks(), quantization="fp8")


def test_quant_context_pairs_scales_with_the_checkpoint(monkeypatch):
    names = quantized_names(_checkpoint_ranks())
    context = _context_with(monkeypatch, {name: 0.01 for name in names})
    assert all(context.should_quantize(name) for name in names)
    assert not context.should_quantize("conv_in")


@pytest.mark.parametrize(("change", "message"), [
    ("missing", "no activation scale"),
    ("unknown", "does not quantize"),
    ("zero", "finite and positive"),
])
def test_quant_context_rejects_a_bad_scale_table(monkeypatch, change, message):
    scales = {name: 0.01 for name in quantized_names(_checkpoint_ranks())}
    if change == "missing":
        scales.pop(sorted(scales)[0])
    elif change == "unknown":
        scales["conv_in"] = 0.01
    else:
        scales[sorted(scales)[0]] = 0.0
    with pytest.raises(ValueError, match=message):
        _context_with(monkeypatch, scales)


def test_unknown_quantization_and_key_are_rejected(tmp_path, monkeypatch):
    with pytest.raises(NotImplementedError, match="fp8"):
        unet_quant_context({}, quantization="nvfp4")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization_module.load_activation_scales("another-checkpoint")


@pytest.mark.parametrize(("field", "value", "message"), [
    ("precision", "fp32", "requires precision fp16"),
    ("quantization", "nvfp4", "quantization none or fp8"),
])
def test_fp8_build_options_fail_before_checkpoint_loading(field, value, message):
    from ..model import build

    request = BuildRequest(
        model_dir=Path("unavailable"), output_path=Path("unused"), family="marigold",
        task="images_text_to_image_edit", precision="fp16", quantization="fp8",
    )
    with pytest.raises(ValueError, match=message):
        build(replace(request, **{field: value}), None)


def test_configure_build_keeps_layer_names_and_turns_off_dual_gemm():
    import tensorrt as trt

    config = SimpleNamespace(profiling_verbosity=None, all_build_routes="peep:match_dual_gemm", build_route="")
    configure_build(config)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert config.build_route == "-peep:match_dual_gemm=off"


def test_calibration_tool_picks_images_in_name_order(tmp_path):
    for name in ("b.jpg", "a.JPEG", "c.png", "d.jpg"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in calibrate_fp8_scales.select_images(tmp_path, 3)] == ["a.JPEG", "b.jpg", "d.jpg"]
    with pytest.raises(ValueError, match="need 4"):
        calibrate_fp8_scales.select_images(tmp_path, 4)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_resnet_and_transformer_build_and_stay_close_to_fp16():
    """A small resnet plus transformer block in FP8 builds, runs FP8 layers and tracks fp16."""
    import tensorrt as trt
    import torch

    from .. import graph, unet
    from ..model import _compile

    rng = np.random.default_rng(0)
    width, shape = 64, (1, 64, 8, 8)
    weights = {}
    for name in ("r.norm1", "r.norm2", "t.norm", *(f"t.transformer_blocks.0.norm{i}" for i in (1, 2, 3))):
        weights[f"{name}.weight"] = np.ones(width, dtype=np.float32)
        weights[f"{name}.bias"] = np.zeros(width, dtype=np.float32)

    def dense(name, out, inp, *, kernel=None, bias=True):
        dims = (out, inp) if kernel is None else (out, inp, kernel, kernel)
        fan_in = inp * (kernel or 1) ** 2
        weights[f"{name}.weight"] = (rng.standard_normal(dims) / np.sqrt(fan_in)).astype(np.float32)
        if bias:
            weights[f"{name}.bias"] = (0.1 * rng.standard_normal(out)).astype(np.float32)

    dense("r.conv1", width, width, kernel=3)
    dense("r.conv2", width, width, kernel=3)
    dense("r.time_emb_proj", width, 16)
    dense("t.proj_in", width, width)
    dense("t.proj_out", width, width)
    for number in (1, 2):
        for projection in ("to_q", "to_k", "to_v"):
            dense(f"t.transformer_blocks.0.attn{number}.{projection}", width, width, bias=False)
        dense(f"t.transformer_blocks.0.attn{number}.to_out.0", width, width)
    dense("t.transformer_blocks.0.ff.net.0.proj", 8 * width, width)
    dense("t.transformer_blocks.0.ff.net.2", width, 4 * width)
    selected = [
        "r.conv1", "t.proj_in", "t.proj_out", "t.transformer_blocks.0.attn1.to_q",
        "t.transformer_blocks.0.attn1.to_k", "t.transformer_blocks.0.attn1.to_v",
        "t.transformer_blocks.0.attn1.to_out.0", "t.transformer_blocks.0.attn2.to_q",
        "t.transformer_blocks.0.attn2.to_out.0", "t.transformer_blocks.0.ff.net.0.proj",
        "t.transformer_blocks.0.ff.net.2",
    ]
    condition = rng.standard_normal((1, 2, width)).astype(np.float32)
    embedding = rng.standard_normal((1, 16)).astype(np.float32)
    source = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    # Activation scales from the input range, as the max calibration does.
    scales = {name: 8.0 / 448.0 for name in selected}

    def populate(quant):
        def define(network):
            x = network.add_input("x", trt.float32, shape)
            h = network.add_cast(x, trt.float16).get_output(0)
            temb = graph.add_constant(network, (1, 16), embedding, dtype=np.float16)
            context = graph.add_constant(network, (1, 2, width), condition, dtype=np.float16)
            h = unet._resnet(network, h, temb, weights, "r", width, quant)
            h = unet._transformer(network, h, context, weights, "t", 1, quant)
            out = network.add_cast(h, trt.float32).get_output(0)
            out.name = "out"
            network.mark_output(out)

        return define

    outputs = {}
    for label, quant, configure in (("fp16", None, None), ("fp8", UNetQuantContext(scales), configure_build)):
        plan = _compile(populate(quant), {"x": shape}, {"out": shape}, verbose=False, configure=configure)
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
        if label == "fp8":
            inspector = engine.create_engine_inspector()
            layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
            assert any("FP8" in json.dumps(layer) or "Fp8" in json.dumps(layer) for layer in layers)
        context = engine.create_execution_context()
        x = source.to("cuda")
        out = torch.empty_like(x)
        context.set_tensor_address("x", x.data_ptr())
        context.set_tensor_address("out", out.data_ptr())
        stream = torch.cuda.current_stream()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        outputs[label] = out.cpu()
    assert torch.isfinite(outputs["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs["fp8"].flatten(), outputs["fp16"].flatten(), dim=0)
    assert cosine > 0.99
