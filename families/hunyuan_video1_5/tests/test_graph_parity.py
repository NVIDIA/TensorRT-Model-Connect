# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine parity on the official HunyuanVideo 1.5 topologies with deterministic weights."""

from __future__ import annotations

from io import BytesIO
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


@pytest.fixture(autouse=True)
def _reference_fp32(monkeypatch):
    import torch

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


def _run(plan, **inputs):
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    buffers, results = [], {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = {trt.float32: torch.float32, trt.int32: torch.int32}[engine.get_tensor_dtype(name)]
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            buffer = inputs[name].to(device="cuda", dtype=dtype).contiguous()
            assert tuple(buffer.shape) == shape
        else:
            buffer = torch.empty(shape, device="cuda", dtype=dtype)
            results[name] = buffer
        assert context.set_tensor_address(name, buffer.data_ptr())
        buffers.append(buffer)
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {k: v.cpu() for k, v in results.items()}


@pytest.mark.parametrize("precision,relative_limit", [("fp32", 2e-4), ("bf16", 0.06)])
def test_denoiser_graph_matches_diffusers(tmp_path, precision, relative_limit):
    import torch
    from diffusers import HunyuanVideo15Transformer3DModel

    from families.hunyuan_video1_5 import trt_ops
    from families.hunyuan_video1_5.denoiser import build_denoiser

    torch.manual_seed(9)
    ref = HunyuanVideo15Transformer3DModel(
        in_channels=9,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=32,
        num_layers=2,
        num_refiner_layers=1,
        mlp_ratio=2.0,
        patch_size=1,
        patch_size_t=1,
        qk_norm="rms_norm",
        text_embed_dim=24,
        text_embed_2_dim=12,
        image_embed_dim=16,
        rope_axes_dim=(8, 12, 12),
        rope_theta=256.0,
        task_type="t2v",
        use_meanflow=False,
    ).eval()
    ref.save_pretrained(tmp_path)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    compute = trt_ops.FP32 if precision == "fp32" else trt_ops.BF16
    ref = ref.to(device="cuda", dtype=dtype)
    plan = BytesIO()
    build_denoiser(
        tmp_path,
        plan,
        frames=2,
        height=3,
        width=4,
        text_tokens=9,
        glyph_tokens=7,
        verbose=False,
        compute=compute,
    )
    latents = torch.randn(1, 4, 2, 3, 4)
    text = torch.randn(9, 24)
    glyph = torch.randn(7, 12)
    time = torch.tensor([[724.0]])
    text_mask = torch.arange(9) < 5
    glyph_mask = torch.arange(7) < 4
    actual = _run(
        plan.getvalue(),
        latents=latents,
        timestep=time,
        text=text,
        text_mask=text_mask,
        glyph=glyph,
        glyph_mask=glyph_mask,
    )["noise"]
    without_glyph = _run(
        plan.getvalue(),
        latents=latents,
        timestep=time,
        text=text,
        text_mask=text_mask,
        glyph=glyph,
        glyph_mask=torch.zeros_like(glyph_mask),
    )["noise"]
    assert (actual - without_glyph).norm() / actual.norm() > 1e-3

    # Reference receives concatenated zero T2V conditioning channels and zero image_embeds.
    zeros_cond = torch.zeros(1, 5, 2, 3, 4, dtype=dtype, device="cuda")
    ref_hidden = torch.cat([latents.to("cuda", dtype), zeros_cond], dim=1)
    image_embeds = torch.zeros(1, 12, 16, dtype=dtype, device="cuda")
    with torch.inference_mode():
        exact = (
            ref(
                hidden_states=ref_hidden,
                timestep=time.flatten().to("cuda", dtype),
                encoder_hidden_states=text.unsqueeze(0).to("cuda", dtype),
                encoder_attention_mask=text_mask.unsqueeze(0).cuda(),
                encoder_hidden_states_2=glyph.unsqueeze(0).to("cuda", dtype),
                encoder_attention_mask_2=glyph_mask.unsqueeze(0).cuda(),
                image_embeds=image_embeds,
            )
            .sample.float()
            .cpu()
        )
    error = ((actual - exact).norm() / exact.norm()).item()
    assert error < relative_limit

    # Left-padded text mask: changing the masked position 0 must not perturb the denoiser output.
    left_mask = torch.tensor([0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool)
    text_alt = text.clone()
    text_alt[0] = text_alt[0] + 50.0
    out_a = _run(
        plan.getvalue(),
        latents=latents,
        timestep=time,
        text=text,
        text_mask=left_mask,
        glyph=glyph,
        glyph_mask=glyph_mask,
    )["noise"]
    out_b = _run(
        plan.getvalue(),
        latents=latents,
        timestep=time,
        text=text_alt,
        text_mask=left_mask,
        glyph=glyph,
        glyph_mask=glyph_mask,
    )["noise"]
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=1e-5)


def test_every_attention_layer_gets_its_own_exact_mask():
    import torch

    from families.hunyuan_video1_5 import trt_ops
    from families.hunyuan_video1_5.denoiser import _attention_bias, _layer_mask

    graph = trt_ops.create_graph(verbose=False, workspace_bytes=1 << 28, optimization_level=0)
    keys = graph.network.add_input("keys", trt_ops.FP32, (6,))
    mask = _attention_bias(graph, keys, (1, 1, 1, 6))
    layers = (0, 1, 53)
    for index in layers:
        layer_mask = _layer_mask(graph, mask, index)
        assert layer_mask is not mask
        layer_mask.name = f"mask{index}"
        graph.network.mark_output(layer_mask)
    keys_value = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    outputs = _run(trt_ops.serialize(graph, "mask"), keys=keys_value)
    expected = ((keys_value - 1.0) * -trt_ops.MASKED_SCORE).reshape(1, 1, 1, 6)
    assert set(outputs) == {f"mask{index}" for index in layers}
    for value in outputs.values():
        assert torch.equal(value, expected)


@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("precision,error_limit", [("fp32", 3e-5), ("bf16", 0.05)])
def test_vae_3d_decoder_matches_diffusers(tmp_path, frames, precision, error_limit):
    import torch
    from diffusers import AutoencoderKLHunyuanVideo15

    from families.hunyuan_video1_5 import trt_ops
    from families.hunyuan_video1_5.vae import build_vae

    torch.manual_seed(17 + frames)
    ref = AutoencoderKLHunyuanVideo15(
        in_channels=3,
        out_channels=3,
        latent_channels=8,
        block_out_channels=(16, 32, 32),
        layers_per_block=1,
        spatial_compression_ratio=4,
        temporal_compression_ratio=2,
        downsample_match_channel=True,
        upsample_match_channel=True,
        scaling_factor=1.03682,
    ).eval()
    ref.save_pretrained(tmp_path)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    compute = trt_ops.FP32 if precision == "fp32" else trt_ops.BF16
    ref = ref.to(device="cuda", dtype=dtype)
    latents = torch.randn(1, 8, frames, 3, 4)
    plan = BytesIO()
    build_vae(tmp_path, plan, frames=frames, height=3, width=4, verbose=False, compute=compute)
    actual = _run(plan.getvalue(), latents=latents)["frames"]
    with torch.inference_mode():
        decoded = ref.decode(latents.to("cuda", dtype) / ref.config.scaling_factor).sample.float()
        exact = (decoded * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)[0].cpu()
    torch.testing.assert_close(actual, exact, rtol=0, atol=error_limit)


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh", "gelu_erf"])
def test_bf16_activations_round_only_at_the_output(activation):
    import torch
    from torch.nn import functional as F

    from families.hunyuan_video1_5 import trt_ops as ops

    graph = ops.create_graph(verbose=False, workspace_bytes=1 << 20, optimization_level=0)
    data = torch.linspace(-4.0, 4.0, 1024).to(torch.bfloat16).float()
    raw = graph.network.add_input("values", ops.FP32, tuple(data.shape))
    x = ops.cast(graph, raw, ops.BF16)
    result = ops.cast(graph, getattr(ops, activation)(graph, x), ops.FP32)
    result.name = "activations"
    graph.network.mark_output(result)
    actual = _run(bytes(ops.serialize(graph, activation)), values=data)["activations"]
    if activation == "silu":
        reference = F.silu(data)
    elif activation == "gelu_tanh":
        reference = F.gelu(data, approximate="tanh")
    else:
        reference = F.gelu(data, approximate="none")
    expected = reference.to(torch.bfloat16).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.002)


def test_overflow_safe_norms_stay_finite_at_large_magnitude():
    import torch

    from families.hunyuan_video1_5 import trt_ops as ops

    graph = ops.create_graph(
        verbose=False, workspace_bytes=1 << 20, optimization_level=0, compute=ops.FP32
    )
    vec = torch.tensor([[1.0e25, -2.0e25, 2.0e25, 0.0]], dtype=torch.float32)
    vol = torch.tensor([1.0e25, -2.0e25, 2.0e25, 0.0], dtype=torch.float32).reshape(1, 4, 1, 1, 1)
    v_in = graph.network.add_input("vec", ops.FP32, tuple(vec.shape))
    c_in = graph.network.add_input("vol", ops.FP32, tuple(vol.shape))
    v_out = ops.rms_norm(graph, v_in, np.ones(4, dtype=np.float32), 1e-6)
    c_out = ops.channel_rms_norm_5d(graph, c_in, np.ones((4, 1, 1, 1), dtype=np.float32))
    v_out.name = "rms"
    c_out.name = "ch_rms"
    graph.network.mark_output(v_out)
    graph.network.mark_output(c_out)
    out = _run(bytes(ops.serialize(graph, "norms")), vec=vec, vol=vol)
    expected = torch.tensor([1.0, -2.0, 2.0, 0.0], dtype=torch.float32) * (2.0 / 3.0)
    torch.testing.assert_close(out["rms"][0], expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["ch_rms"].reshape(-1), expected, rtol=1e-5, atol=1e-5)


def test_causal_replicate_padding_matches_torch():
    import torch
    from torch.nn import functional as F

    from families.hunyuan_video1_5 import trt_ops as ops

    graph = ops.create_graph(
        verbose=False, workspace_bytes=1 << 20, optimization_level=0, compute=ops.FP32
    )
    data = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(1, 2, 3, 4, 5)
    inp = graph.network.add_input("x", ops.FP32, tuple(data.shape))
    padded = ops.pad_replicate_axis(graph, inp, 2, 2, 0)
    padded = ops.pad_replicate_axis(graph, padded, 3, 1, 1)
    padded = ops.pad_replicate_axis(graph, padded, 4, 1, 1)
    padded.name = "padded"
    graph.network.mark_output(padded)
    actual = _run(bytes(ops.serialize(graph, "pad")), x=data)["padded"]
    expected = F.pad(data, (1, 1, 1, 1, 2, 0), mode="replicate")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_vae_causal_mid_attention_reduces_1024_channels_in_fp32():
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import HunyuanVideo15AttnBlock
    from torch.nn import functional as F

    from families.hunyuan_video1_5 import trt_ops as ops
    from families.hunyuan_video1_5.vae import _mid_attention

    graph = ops.create_graph(verbose=False, workspace_bytes=2 << 30, optimization_level=3)
    generator = torch.Generator().manual_seed(63)
    frames, hw = 3, 16
    shape = (1, 1, frames * hw, 1024)
    tensors = {
        name: torch.randn(shape, generator=generator).to(torch.bfloat16).float()
        for name in ("query", "key", "value")
    }
    inputs = [
        ops.cast(graph, graph.network.add_input(name, ops.FP32, shape), ops.BF16)
        for name in ("query", "key", "value")
    ]
    result = ops.cast(graph, _mid_attention(graph, *inputs, frames=frames, hw=hw), ops.FP32)
    result.name = "context"
    graph.network.mark_output(result)
    actual = _run(bytes(ops.serialize(graph, "VAE attention")), **tensors)["context"]
    mask = HunyuanVideo15AttnBlock.prepare_causal_attention_mask(
        frames, hw, torch.float32, torch.device("cpu"), batch_size=1
    )
    expected_fp32 = F.scaled_dot_product_attention(
        tensors["query"], tensors["key"], tensors["value"], attn_mask=mask.unsqueeze(1)
    )
    expected = expected_fp32.to(torch.bfloat16).float()
    # One BF16 ULP at output magnitude ~0.33 is 2^-9 (~0.00195); verify both BF16 ULP and FP32 mean.
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.0)
    assert (actual - expected_fp32).abs().mean().item() < 1e-3


@pytest.mark.parametrize("precision,limit", [("fp32", 3e-5), ("bf16", 0.045)])
def test_qwen_cutoff_and_rope_match_hidden_states(tmp_path, precision, limit):
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel

    from families.hunyuan_video1_5 import trt_ops
    from families.hunyuan_video1_5.qwen import build_text_encoder_plan, load_text_encoder

    torch.manual_seed(41)
    config = Qwen2_5_VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        rope_scaling={"rope_type": "default", "mrope_section": [4, 6, 6]},
    )
    ref = Qwen2_5_VLTextModel(config).eval()
    config.save_pretrained(tmp_path)
    stored_config = json.loads((tmp_path / "config.json").read_text())
    if "rope_parameters" in stored_config:
        rotary = stored_config.pop("rope_parameters")
        stored_config["rope_theta"] = rotary["rope_theta"]
        stored_config["rope_scaling"] = rotary
    (tmp_path / "config.json").write_text(json.dumps(stored_config))
    save_file(
        {k: v.contiguous() for k, v in ref.state_dict().items()}, tmp_path / "model.safetensors"
    )

    args, weights = load_text_encoder(tmp_path)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    compute = trt_ops.FP32 if precision == "fp32" else trt_ops.BF16
    plan = BytesIO()
    build_text_encoder_plan(
        args,
        weights,
        plan,
        prefix_tokens=2,
        text_tokens=7,
        verbose=False,
        compute=compute,
    )
    ids = torch.tensor([7, 31, 15, 3, 20, 48, 10, 60, 89], dtype=torch.int32)
    result = _run(plan.getvalue(), input_ids=ids)["text_hidden"]
    ref.to(device="cuda", dtype=dtype)
    with torch.inference_mode():
        output = ref(input_ids=ids[None, :].long().cuda(), output_hidden_states=True)
    expected = output.hidden_states[-3][0, 2:].float().cpu()
    error = ((result - expected).norm() / expected.norm()).item()
    assert error < limit


def test_byt5_relative_bias_and_padding_match_reference(tmp_path):
    import torch
    from transformers import T5Config, T5EncoderModel

    from families.hunyuan_video1_5.byt5 import build_byt5

    torch.manual_seed(42)
    ref = T5EncoderModel(
        T5Config(
            vocab_size=32,
            d_model=32,
            d_ff=64,
            d_kv=16,
            num_heads=2,
            num_layers=2,
            feed_forward_proj="gated-gelu",
            dropout_rate=0.0,
        )
    ).eval()
    ref.save_pretrained(tmp_path)
    plan = BytesIO()
    build_byt5(tmp_path, plan, 8, verbose=False)
    ids = torch.tensor([4, 1, 7, 3, 1, 0, 0, 0], dtype=torch.int32)
    mask = torch.arange(ids.numel()) < 5
    scores = torch.where(mask, 0.0, -1e9).reshape(1, 1, 1, -1)
    actual = _run(plan.getvalue(), input_ids=ids, attention_bias=scores)["glyph_hidden"]
    ref.cuda()
    with torch.inference_mode():
        expected = (
            ref(input_ids=ids[None, :].long().cuda(), attention_mask=mask[None, :].cuda())
            .last_hidden_state[0]
            .cpu()
        )
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
