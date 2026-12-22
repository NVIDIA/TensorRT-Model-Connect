# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the UNet: weight scales, the recipe, the scale table, the tool, the build."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.stable_video_diffusion import calibrate_fp8_scales
from families.stable_video_diffusion import quantization as quantization_module
from families.stable_video_diffusion.quantization import (
    ACTIVATION_SCALES_FILENAME,
    UNetQuantContext,
    configure_build,
    is_quantized,
    quantize_fp8_weight,
    quantized_names,
    scale_key,
    unet_quant_context,
)

# The UNet config of stabilityai/stable-video-diffusion-img2vid-xt.
XT_UNET = {
    "addition_time_embed_dim": 256,
    "block_out_channels": [320, 640, 1280, 1280],
    "cross_attention_dim": 1024,
    "down_block_types": ["CrossAttnDownBlockSpatioTemporal"] * 3 + ["DownBlockSpatioTemporal"],
    "in_channels": 8,
    "layers_per_block": 2,
    "num_attention_heads": [5, 10, 20, 20],
    "num_frames": 25,
    "out_channels": 4,
    "projection_class_embeddings_input_dim": 768,
    "sample_size": 96,
    "transformer_layers_per_block": 1,
    "up_block_types": ["UpBlockSpatioTemporal"] + ["CrossAttnUpBlockSpatioTemporal"] * 3,
}


def _in_recipe(name: str) -> bool:
    """The FP8 layer groups, written out independently of the module's regexes."""
    return (
        name.endswith((".temporal_res_block.conv1", ".temporal_res_block.conv2"))
        or name.endswith((".downsamplers.0.conv", ".upsamplers.0.conv"))
        or (
            ".temporal_transformer_blocks.0." in name
            and name.endswith((".ff.net.0.proj", ".ff.net.2", ".ff_in.net.0.proj", ".ff_in.net.2"))
        )
        or (
            ".attentions." in name
            and ".temporal_transformer_blocks." not in name
            and name.endswith(".transformer_blocks.0.ff.net.2")
        )
    )


def _xt_shapes() -> dict:
    """Parameter shapes of the img2vid-xt UNet, from diffusers without allocating weights."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    with torch.device("meta"):
        unet = diffusers.UNetSpatioTemporalConditionModel(**XT_UNET)
    return {
        key: SimpleNamespace(ndim=value.dim(), shape=tuple(value.shape))
        for key, value in unet.state_dict().items()
    }


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.random.default_rng(0).normal(0.0, 0.05, (64, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: at most 1/16 relative error per value, above the subnormals.
    assert np.max(np.abs(restored - weight)) <= np.abs(weight).max() / 16
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max(), rel=1e-6)


@pytest.mark.parametrize("weight", [np.zeros((4, 4)), np.full((4, 4), np.nan)])
def test_weights_without_a_finite_amax_are_refused(weight):
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_recipe_quantizes_the_low_error_layer_groups_only():
    shapes = _xt_shapes()
    names = quantized_names(shapes)
    candidates = sorted(
        key[: -len(".weight")]
        for key, value in shapes.items()
        if key.endswith(".weight") and value.ndim in (2, 4, 5)
    )
    assert names == [name for name in candidates if _in_recipe(name)]
    assert len(names) == 130
    ranks = {shapes[f"{name}.weight"].ndim for name in names}
    assert ranks == {2, 4, 5}  # linears, spatial and temporal convolutions
    assert not any(is_quantized(name, 1) for name in candidates)  # norms never


def test_committed_scales_cover_exactly_the_quantized_layers():
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text(
            encoding="utf-8"
        )
    )
    scales = table[scale_key(XT_UNET)]
    assert sorted(scales) == quantized_names(_xt_shapes())
    assert all(0 < value < math.inf for value in scales.values())


def test_other_unet_configs_have_no_scales():
    assert scale_key(XT_UNET) == "svd-xt-f25"
    with pytest.raises(NotImplementedError, match="img2vid-xt"):
        scale_key({**XT_UNET, "num_frames": 14})


def _context_inputs():
    ff = "down_blocks.0.attentions.0.temporal_transformer_blocks.0.ff.net.2"
    conv = "down_blocks.0.resnets.0.temporal_res_block.conv1"
    weights = {
        f"{conv}.weight": np.ones((4, 4, 3, 1, 1)),
        f"{ff}.weight": np.ones((4, 4)),
        "down_blocks.0.attentions.0.proj_in.weight": np.ones((4, 4)),
        "conv_in.weight": np.ones((4, 8, 3, 3)),
    }
    names = quantized_names(weights)
    assert names == [ff, conv]
    return weights, names


def test_context_pairs_the_scales_with_the_checkpoint(monkeypatch):
    weights, names = _context_inputs()
    monkeypatch.setattr(
        quantization_module, "load_activation_scales", lambda key: {name: 0.5 for name in names}
    )
    context = unet_quant_context(weights, XT_UNET, quantization="fp8")
    assert context.should_quantize(names[0]) and not context.should_quantize("conv_in")
    assert not context.should_quantize(None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda scales: scales.pop(next(iter(scales))), "no activation scale"),
        (lambda scales: scales.update({"conv_in": 0.5}), "does not quantize"),
        (lambda scales: scales.update({next(iter(scales)): 0.0}), "finite and positive"),
        (lambda scales: scales.update({next(iter(scales)): float("nan")}), "finite and positive"),
    ],
)
def test_context_refuses_a_table_that_does_not_match(monkeypatch, change, message):
    weights, names = _context_inputs()
    scales = {name: 0.5 for name in names}
    change(scales)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda key: scales)
    with pytest.raises(ValueError, match=message):
        unet_quant_context(weights, XT_UNET, quantization="fp8")


def test_context_refuses_other_quantizations():
    with pytest.raises(NotImplementedError, match="fp8"):
        unet_quant_context({}, XT_UNET, quantization="nvfp4")


def test_configure_build_keeps_kernel_names():
    trt = pytest.importorskip("tensorrt")
    config = SimpleNamespace(profiling_verbosity=None)
    configure_build(config)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def test_calibration_images_are_landscape_and_fitted_to_the_video():
    from PIL import Image

    assert calibrate_fp8_scales.is_landscape(640, 480)
    assert not calibrate_fp8_scales.is_landscape(480, 640)
    assert not calibrate_fp8_scales.is_landscape(500, 300)
    fitted = calibrate_fp8_scales.fit(Image.new("RGB", (640, 480)), 576, 1024)
    assert fitted.size == (1024, 576)


def test_calibration_command_line(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda path: seen.update(path=path))
    monkeypatch.setattr("sys.argv", ["calibrate", "--model-dir", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert seen == {"path": tmp_path}


def test_fp8_unet_graph_matches_diffusers():
    """A small FP8 UNet with scales calibrated on its own inputs stays close to diffusers and
    runs its quantized layers as FP8 kernels."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from families.stable_video_diffusion import unet_builder
    from families.stable_video_diffusion.model import _compile
    from families.stable_video_diffusion.tests import test_graphs as graphs

    model, cfg = graphs._tiny_unet()
    weights = graphs._weights(model)
    frames = graphs.FRAMES
    generator = torch.Generator().manual_seed(7)
    sample = torch.randn((2, frames, 8, 16, 24), generator=generator).cuda()
    context = torch.randn((2, 1, 24), generator=generator).cuda()
    context[0] = 0.0
    timestep = torch.tensor([0.25 * math.log(30.0)], dtype=torch.float32).cuda()
    time_ids = torch.tensor([[6.0, 127.0, 0.02]], dtype=torch.float32).cuda()
    names = quantized_names(weights)
    modules = dict(model.named_modules())
    amax = {}
    hooks = [
        modules[name].register_forward_pre_hook(
            lambda _module, args, name=name: amax.__setitem__(name, float(args[0].abs().max()))
        )
        for name in names
    ]
    with torch.no_grad():
        expected = model(
            sample, timestep[0], encoder_hidden_states=context, added_time_ids=time_ids.repeat(2, 1)
        ).sample
    for hook in hooks:
        hook.remove()
    quant = UNetQuantContext({name: amax[name] / 448.0 for name in names})

    plan = _compile(
        lambda network: unet_builder.build_unet(
            network, weights, cfg, frames, 16, 24, trt.float16, quant
        ),
        work=trt.float16,
        verbose=False,
        configure=configure_build,
    )
    actual = graphs._run(
        plan,
        {
            "sample": sample,
            "timestep": timestep,
            "encoder_hidden_states": context,
            "added_time_ids": time_ids,
        },
        {"noise_pred": (2, frames, 4, 16, 24)},
    )["noise_pred"]
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    print(
        f"fp8 tiny unet: relative error {graphs._relative_error(actual, expected):.4f} "
        f"cosine {float(cosine):.5f}"
    )
    assert graphs._relative_error(actual, expected) <= 0.15
    assert float(cosine) >= 0.99

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    layers = json.loads(info)["Layers"]
    assert sum("FP8" in json.dumps(layer) for layer in layers) >= len(names) // 2
