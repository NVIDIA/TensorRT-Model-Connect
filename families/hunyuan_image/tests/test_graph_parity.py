# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine parity on the official topology with small deterministic parameters."""

from io import BytesIO
import json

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
    from diffusers import HunyuanImageTransformer2DModel

    from families.hunyuan_image import trt_ops
    from families.hunyuan_image.denoiser import build_denoiser

    torch.manual_seed(9)
    ref = HunyuanImageTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=32,
        num_layers=2,
        num_single_layers=2,
        num_refiner_layers=1,
        mlp_ratio=2,
        text_embed_dim=24,
        text_embed_2_dim=12,
        rope_axes_dim=(16, 16),
    ).eval()
    ref.save_pretrained(tmp_path)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    compute = trt_ops.FP32 if precision == "fp32" else trt_ops.BF16
    ref = ref.to(device="cuda", dtype=dtype)
    plan = BytesIO()
    build_denoiser(
        tmp_path,
        plan,
        height=4,
        width=6,
        text_tokens=9,
        glyph_tokens=7,
        verbose=False,
        compute=compute,
    )
    x, text, glyph = torch.randn(1, 4, 4, 6), torch.randn(9, 24), torch.randn(7, 12)
    time = torch.tensor([[724.0]])
    text_mask = torch.arange(9) < 5
    glyph_mask = torch.arange(7) < 4
    actual = _run(
        plan.getvalue(),
        latents=x,
        timestep=time,
        text=text,
        text_mask=text_mask,
        glyph=glyph,
        glyph_mask=glyph_mask,
    )["noise"]
    without_glyph = _run(
        plan.getvalue(),
        latents=x,
        timestep=time,
        text=text,
        text_mask=text_mask,
        glyph=glyph,
        glyph_mask=torch.zeros_like(glyph_mask),
    )["noise"]
    assert (actual - without_glyph).norm() / actual.norm() > 1e-3
    with torch.inference_mode():
        exact = (
            ref(
                hidden_states=x.to("cuda", dtype),
                timestep=time.flatten().to("cuda", dtype),
                encoder_hidden_states=text.unsqueeze(0).to("cuda", dtype),
                encoder_attention_mask=text_mask.unsqueeze(0).cuda(),
                encoder_hidden_states_2=glyph.unsqueeze(0).to("cuda", dtype),
                encoder_attention_mask_2=glyph_mask.unsqueeze(0).cuda(),
            )
            .sample.float()
            .cpu()
        )
    error = ((actual - exact).norm() / exact.norm()).item()
    assert error < relative_limit


@pytest.mark.parametrize("precision,error_limit", [("fp32", 3e-5), ("bf16", 0.05)])
def test_vae_graph_matches_diffusers(tmp_path, precision, error_limit):
    import torch
    from diffusers import AutoencoderKLHunyuanImage

    from families.hunyuan_image import trt_ops
    from families.hunyuan_image.vae import build_vae

    torch.manual_seed(17)
    ref = AutoencoderKLHunyuanImage(
        in_channels=3,
        out_channels=3,
        latent_channels=8,
        block_out_channels=(32, 64),
        layers_per_block=1,
        spatial_compression_ratio=2,
        sample_size=12,
        scaling_factor=0.75,
    ).eval()
    ref.save_pretrained(tmp_path)
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    compute = trt_ops.FP32 if precision == "fp32" else trt_ops.BF16
    ref = ref.to(device="cuda", dtype=dtype)
    x = torch.randn(1, 8, 4, 6)
    plan = BytesIO()
    build_vae(tmp_path, plan, height=4, width=6, verbose=False, compute=compute)
    actual = _run(plan.getvalue(), latents=x)["pixels"]
    with torch.inference_mode():
        decoded = ref.decode(x.to("cuda", dtype) / ref.config.scaling_factor).sample.float()
        exact = (decoded * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu()
    torch.testing.assert_close(actual, exact, rtol=0, atol=error_limit)


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
def test_bf16_activations_round_only_at_the_output(activation):
    import torch
    from torch.nn import functional as F

    from families.hunyuan_image import trt_ops as ops

    graph = ops.create_graph(verbose=False, workspace_bytes=1 << 20, optimization_level=0)
    data = torch.linspace(-4.0, 4.0, 1024).to(torch.bfloat16).float()
    raw = graph.network.add_input("values", ops.FP32, tuple(data.shape))
    x = ops.cast(graph, raw, ops.BF16)
    result = ops.cast(graph, getattr(ops, activation)(graph, x), ops.FP32)
    result.name = "activations"
    graph.network.mark_output(result)
    actual = _run(bytes(ops.serialize(graph, activation)), values=data)["activations"]
    reference = F.silu(data) if activation == "silu" else F.gelu(data, approximate="tanh")
    expected = reference.to(torch.bfloat16).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.002)


def test_vae_attention_reduces_full_spatial_grid_in_fp32():
    import torch
    from torch.nn import functional as F

    from families.hunyuan_image import trt_ops as ops
    from families.hunyuan_image.vae import _mid_attention

    graph = ops.create_graph(verbose=False, workspace_bytes=2 << 30, optimization_level=3)
    generator = torch.Generator().manual_seed(63)
    q_shape = (1, 1, 8, 1024)
    kv_shape = (1, 1, 4096, 1024)
    tensors = {
        name: torch.randn(shape, generator=generator).to(torch.bfloat16).float()
        for name, shape in (("query", q_shape), ("key", kv_shape), ("value", kv_shape))
    }
    inputs = [
        ops.cast(graph, graph.network.add_input(name, ops.FP32, tuple(value.shape)), ops.BF16)
        for name, value in tensors.items()
    ]
    result = ops.cast(graph, _mid_attention(graph, *inputs), ops.FP32)
    result.name = "context"
    graph.network.mark_output(result)
    actual = _run(bytes(ops.serialize(graph, "VAE attention")), **tensors)["context"]
    expected = F.scaled_dot_product_attention(*tensors.values()).to(torch.bfloat16).float()
    torch.testing.assert_close(actual, expected, atol=2.5e-4, rtol=0.0)


@pytest.mark.parametrize("precision,limit", [("fp32", 3e-5), ("bf16", 0.045)])
def test_qwen_cutoff_and_rope_match_hidden_states(tmp_path, precision, limit):
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    from families.hunyuan_image import trt_ops
    from families.hunyuan_image.qwen import build_text_encoder_plan, load_text_encoder

    torch.manual_seed(41)
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 6, 6]},
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2},
    )
    ref = Qwen2_5_VLForConditionalGeneration(config).eval()
    config.save_pretrained(tmp_path)
    stored_config = json.loads((tmp_path / "config.json").read_text())
    stored_text = stored_config["text_config"]
    rotary = stored_text.pop("rope_parameters")
    stored_text["rope_theta"] = rotary["rope_theta"]
    stored_text["rope_scaling"] = rotary
    (tmp_path / "config.json").write_text(json.dumps(stored_config))
    # The checkpoint stores the language model with the pre-Transformers-5 prefix.
    prefix = "model.language_model."
    stored = {
        "model." + name[len(prefix) :]: tensor.contiguous()
        for name, tensor in ref.state_dict().items()
        if name.startswith(prefix)
    }
    save_file(stored, tmp_path / "model.safetensors")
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

    from families.hunyuan_image.byt5 import build_byt5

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
