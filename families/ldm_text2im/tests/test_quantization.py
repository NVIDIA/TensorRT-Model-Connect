# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, committed scales, Q/DQ export and request validation of the LDM UNet."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from families.ldm_text2im import calibrate_fp8_scales, model, quantization

# unet/config.json of CompVis/ldm-text2im-large-256 (pinned revision).
UNET_CONFIG = {
    "act_fn": "silu",
    "attention_head_dim": 8,
    "block_out_channels": [320, 640, 1280, 1280],
    "center_input_sample": False,
    "down_block_types": [
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "DownBlock2D",
    ],
    "downsample_padding": 1,
    "flip_sin_to_cos": True,
    "freq_shift": 0,
    "in_channels": 4,
    "layers_per_block": 2,
    "mid_block_scale_factor": 1,
    "norm_eps": 1e-05,
    "norm_num_groups": 32,
    "out_channels": 4,
    "sample_size": 32,
    "up_block_types": [
        "UpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
    ],
}
TINY_UNET_CONFIG = {
    "block_out_channels": [32, 64],
    "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
    "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
    "layers_per_block": 1,
    "cross_attention_dim": 32,
    "attention_head_dim": 4,
    "norm_num_groups": 8,
    "sample_size": 8,
    "in_channels": 4,
    "out_channels": 4,
}


def _unet(config, device=None):
    from diffusers import UNet2DConditionModel

    if device is None:
        torch.manual_seed(0)
        return UNet2DConditionModel(**config).eval()
    with torch.device(device):
        return UNet2DConditionModel(**config)


def _entry(unet, scale=0.02):
    names = quantization.quantized_names(unet)
    modules = dict(unet.named_modules())
    return {
        "activation_scales": dict.fromkeys(names, scale),
        "weight_amax": {name: float(modules[name].weight.abs().max()) for name in names},
    }


def test_recipe_keeps_sensitive_layers_fp16():
    conv, linear = torch.nn.Conv2d(4, 4, 3), torch.nn.Linear(4, 4)
    for name in (
        "conv_in",
        "conv_out",
        "down_blocks.0.resnets.0.conv_shortcut",
        "down_blocks.0.resnets.1.conv2",
        "up_blocks.1.resnets.2.time_emb_proj",
        "time_embedding.linear_1",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0",
    ):
        assert not quantization.is_quantized(name, conv if "conv" in name else linear), name
    for name, module in (
        ("down_blocks.0.resnets.0.conv1", conv),
        ("down_blocks.1.downsamplers.0.conv", conv),
        ("up_blocks.1.upsamplers.0.conv", conv),
        ("down_blocks.0.attentions.0.proj_in", conv),
        ("down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k", linear),
        ("mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj", linear),
        ("mid_block.attentions.0.transformer_blocks.0.ff.net.2", linear),
    ):
        assert quantization.is_quantized(name, module), name
    assert not quantization.is_quantized("down_blocks.0.resnets.0.norm1", torch.nn.GroupNorm(2, 4))


def test_committed_scales_cover_exactly_the_quantized_layers():
    unet = _unet(UNET_CONFIG, device="meta")
    names = quantization.quantized_names(unet)
    entry = quantization.load_activation_scales(quantization.scale_key(UNET_CONFIG))
    assert len(names) == 188
    assert sorted(entry["activation_scales"]) == names
    assert sorted(entry["weight_amax"]) == names
    for table in (entry["activation_scales"], entry["weight_amax"]):
        assert all(math.isfinite(value) and value > 0 for value in table.values())


def test_scale_key_refuses_other_unet_configs():
    config = {k: v for k, v in UNET_CONFIG.items() if k != "sample_size"}
    with pytest.raises(NotImplementedError, match="not calibrated"):
        quantization.scale_key(config)
    with pytest.raises(NotImplementedError, match="not calibrated"):
        quantization.scale_key({**UNET_CONFIG, "block_out_channels": [320, 640, 1280]})
    with pytest.raises(NotImplementedError, match="not calibrated"):
        quantization.scale_key({**UNET_CONFIG, "cross_attention_dim": 768})
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.load_activation_scales("ldm-other")


def test_fake_quantization_rounds_to_e4m3_and_saturates():
    scale = 0.01
    values = torch.tensor([0.0, 0.0123, -1.0, 4.48, 10.0, -10.0])
    result = quantization.quantize_dequantize(values, scale)
    codes = result / scale
    assert torch.equal(codes, codes.to(torch.float8_e4m3fn).float())
    assert result[4] == pytest.approx(4.48) and result[5] == pytest.approx(-4.48)
    assert result[0] == 0
    assert torch.allclose(result[:4], values[:4], rtol=2**-4, atol=0)


def test_weight_scale_refuses_all_zero_weights():
    assert quantization.weight_scale(torch.tensor([0.5, -2.24])) == pytest.approx(2.24 / 448)
    with pytest.raises(ValueError, match="finite positive amax"):
        quantization.weight_scale(torch.zeros(4))


def test_quantized_unet_exports_qdq_for_every_quantized_layer(tmp_path):
    import onnx

    unet = _unet(TINY_UNET_CONFIG)
    inputs = (torch.randn(1, 4, 8, 8), torch.tensor([10.0]), torch.randn(1, 5, 32))
    with torch.no_grad():
        expected = unet(inputs[0], inputs[1], encoder_hidden_states=inputs[2]).sample
    names = quantization.quantized_names(unet)
    count = quantization.quantize_unet(unet, _entry(unet, scale=0.05))
    assert count == len(names) > 0
    modules = dict(unet.named_modules())
    assert all(type(modules[name]).__name__ in ("FP8Conv2d", "FP8Linear") for name in names)
    with torch.no_grad():
        actual = unet(inputs[0], inputs[1], encoder_hidden_states=inputs[2]).sample
    assert torch.isfinite(actual).all()
    assert (actual - expected).norm() / expected.norm() < 0.1

    class Wrapped(torch.nn.Module):
        def __init__(self, body):
            super().__init__()
            self.body = body

        def forward(self, sample, timestep, context):
            return self.body(sample, timestep, encoder_hidden_states=context, return_dict=False)[0]

    path = tmp_path / "unet.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            Wrapped(unet), inputs, str(path), opset_version=quantization.ONNX_OPSET, dynamo=False
        )
    nodes = [node.op_type for node in onnx.load(str(path)).graph.node]
    assert nodes.count("QuantizeLinear") == nodes.count("DequantizeLinear") == 2 * count


def test_quantize_unet_refuses_other_weights_and_missing_scales():
    unet = _unet(TINY_UNET_CONFIG)
    entry = _entry(unet)
    name = next(iter(entry["weight_amax"]))
    other = {**entry, "weight_amax": {**entry["weight_amax"], name: 2 * entry["weight_amax"][name]}}
    with pytest.raises(NotImplementedError, match="do not match these weights"):
        quantization.quantize_unet(unet, other)
    missing = {
        **entry,
        "activation_scales": {k: v for k, v in entry["activation_scales"].items() if k != name},
    }
    with pytest.raises(ValueError, match="no FP8 activation scale"):
        quantization.quantize_unet(unet, missing)
    extra = {**entry, "activation_scales": {**entry["activation_scales"], "conv_in": 0.1}}
    with pytest.raises(ValueError, match="not quantized"):
        quantization.quantize_unet(unet, extra)
    zero = {**entry, "activation_scales": {**entry["activation_scales"], name: 0.0}}
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.quantize_unet(unet, zero)


def _request(tmp_path, **changes):
    fields = dict(
        task="text_to_image",
        backend="trt",
        precision="fp16",
        quantization="fp8",
        dynamic_kv_cache=False,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        fp32_layers=None,
        video_num_frames=None,
        mtp_seq_len=None,
        max_sequence_length=None,
        image_height=None,
        image_width=None,
        model_dir=tmp_path,
        verbose=False,
    )
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_build_refuses_unsupported_quantization_requests(tmp_path):
    with pytest.raises(NotImplementedError, match="requires precision=fp16"):
        model.build(_request(tmp_path, precision="fp32"), writer=None)
    with pytest.raises(NotImplementedError, match="none or fp8"):
        model.build(_request(tmp_path, quantization="nvfp4"), writer=None)


def test_build_refuses_an_uncalibrated_unet_before_reading_weights(tmp_path):
    (tmp_path / "unet").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "LDMTextToImagePipeline"})
    )
    (tmp_path / "unet" / "config.json").write_text(
        json.dumps({**UNET_CONFIG, "block_out_channels": [128, 256, 512, 512]})
    )
    with pytest.raises(NotImplementedError, match="not calibrated"):
        model.build(_request(tmp_path), writer=None)


def test_configure_build_keeps_kernel_names_and_turns_off_dual_gemm():
    import tensorrt as trt

    config = SimpleNamespace(all_build_routes="peep:match_dual_gemm other", build_route="")
    quantization.configure_build(config)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert config.build_route == "-peep:match_dual_gemm=off"


def test_calibration_prompts_come_from_the_seeded_pool(tmp_path):
    rows = ["Prompt\tCategory"] + [f"a calibration prompt number {i}\tx" for i in range(300)]
    path = tmp_path / "PartiPrompts.tsv"
    path.write_text("\n".join(rows + ["short\tx", rows[1]]) + "\n", encoding="utf-8")
    first = calibrate_fp8_scales.select_prompts(path, 128)
    assert len(first) == len(set(first)) == 128
    assert first == calibrate_fp8_scales.select_prompts(path, 128)
    assert first[:16] == calibrate_fp8_scales.select_prompts(path, 16)
    for count in (0, 257):
        with pytest.raises(ValueError, match="--prompts"):
            calibrate_fp8_scales.select_prompts(path, count)
