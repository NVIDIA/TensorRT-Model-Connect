# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify exported expert and rotary math against the original implementation."""

import pytest


@pytest.mark.parametrize("columns", [1, 3])
def test_exported_experts_accumulate_in_source_order(tmp_path, columns):
    import tensorrt as trt
    import torch
    from families.nucleus_image.graph import accumulate_by_expert, export_plan

    if not torch.cuda.is_available():
        pytest.skip("TensorRT expert accumulation requires CUDA")

    class Accumulate(torch.nn.Module):
        def forward(self, base, indices, updates):
            return accumulate_by_expert(base, indices, updates)

    base = torch.tensor([1.0, 2.0, 3.0, 4.0])[:, None].repeat(1, columns)
    indices = torch.tensor([[1, 3], [1, 0], [1, 2]], dtype=torch.int64)
    updates = torch.tensor([[1e8, 0.25], [-1e8, 1.0], [1.0, -0.75]])
    updates = updates[:, :, None].repeat(1, 1, columns)
    expected = base.scatter_add(
        0, indices.reshape(-1, 1).expand(-1, columns), updates.reshape(-1, columns)
    )
    names = ("base", "indices", "updates")
    plan = export_plan(Accumulate(), (base, indices, updates), names, "result", tmp_path)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    inputs = (base.cuda(), indices.cuda(), updates.cuda())
    for name, value in zip(names, inputs, strict=True):
        assert context.set_tensor_address(name, value.data_ptr())
    result = torch.empty_like(inputs[0])
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.current_stream()
    for _ in range(3):
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


def test_exported_rotary_accepts_runtime_text_lengths(tmp_path):
    import tensorrt as trt
    import torch
    from families.nucleus_image.graph import export_plan, rotate

    if not torch.cuda.is_available():
        pytest.skip("TensorRT text profile execution requires CUDA")

    class Rotary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            axis = (torch.arange(256) % 2).view(-1, 1).expand(-1, 2).float()
            self.register_buffer("cosine", axis)
            self.register_buffer("sine", 1 - axis)

        def forward(self, hidden, attention_mask):
            tokens = hidden.shape[1]
            rotated = rotate(hidden, self.cosine[:tokens], self.sine[:tokens])
            return rotated * attention_mask[:, :, None, None]

    graph = Rotary()
    names = ("hidden", "attention_mask")
    example = (torch.ones(1, 256, 2, 4), torch.ones(1, 256, dtype=torch.int32))
    plan = export_plan(graph, example, names, "output", tmp_path, text_inputs=names)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    stream = torch.cuda.current_stream()
    graph.cuda()
    for tokens in (80, 72, 256, 8):
        hidden = torch.arange(tokens * 8, device="cuda", dtype=torch.float32).reshape(
            1, tokens, 2, 4
        )
        mask = torch.ones(1, tokens, dtype=torch.int32, device="cuda")
        mask[:, -1] = 0
        for name, tensor in zip(names, (hidden, mask), strict=True):
            assert context.set_input_shape(name, tuple(tensor.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())
        result = torch.empty(tuple(context.get_tensor_shape("output")), device="cuda")
        assert context.set_tensor_address("output", result.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(result, graph(hidden, mask), atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_timestep_frequency_lattice_survives_moving_to_the_export_device(device):
    import torch
    from diffusers.models.embeddings import Timesteps
    from families.nucleus_image.graph import FixedTimesteps

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA frequency comparison requires a GPU")
    projection = Timesteps(2048, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
    times = torch.tensor([1.0, 2 / 3, 1 / 3, 0.5, 0.6], device=device)
    expected = projection(times).cpu()
    fixed = FixedTimesteps(projection, torch.device(device)).cpu()
    torch.testing.assert_close(fixed(times.cpu()), expected, atol=1.3e-7, rtol=1e-6)


def test_equal_capacity_experts_match_upstream():
    import torch
    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts
    from families.nucleus_image.graph import EqualCapacityExperts

    torch.manual_seed(95)
    original = SwiGLUExperts(16, 24, 4, use_grouped_mm=False).eval()
    with torch.no_grad():
        original.gate_up_proj.normal_(0, 0.1)
        original.down_proj.normal_(0, 0.1)
        hidden = torch.randn(20, 16)
        counts = torch.full((4,), 5, dtype=torch.long)
        torch.testing.assert_close(
            EqualCapacityExperts(original)(hidden), original(hidden, counts), atol=1e-6, rtol=1e-5
        )


def test_real_rotary_matches_complex_product():
    import torch
    from diffusers.models.transformers.transformer_nucleusmoe_image import _apply_rotary_emb_nucleus
    from families.nucleus_image.graph import rotate

    torch.manual_seed(96)
    hidden = torch.randn(1, 13, 4, 32)
    angles = torch.randn(13, 16)
    frequencies = torch.polar(torch.ones_like(angles), angles)
    expected = _apply_rotary_emb_nucleus(hidden, frequencies, use_real=False)
    torch.testing.assert_close(
        rotate(hidden, frequencies.real, frequencies.imag), expected, atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("text_tokens", [80, 256])
def test_complete_denoising_matches_upstream_with_masked_text(text_tokens):
    import copy
    import torch
    from diffusers import NucleusMoEImageTransformer2DModel
    from diffusers.models.transformers.transformer_nucleusmoe_image import SwiGLUExperts
    from families.nucleus_image.graph import DenoisingGraph

    torch.manual_seed(97)
    original = NucleusMoEImageTransformer2DModel(
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        joint_attention_dim=24,
        axes_dims_rope=(2, 2, 4),
        num_experts=4,
        moe_intermediate_dim=16,
        dense_moe_strategy="all_moe",
        capacity_factors=2.0,
        use_grouped_mm=False,
    ).eval()
    for module in original.modules():
        if isinstance(module, SwiGLUExperts):
            with torch.no_grad():
                module.gate_up_proj.normal_(0, 0.1)
                module.down_proj.normal_(0, 0.1)
    exported = DenoisingGraph(copy.deepcopy(original)).eval()
    sample = torch.randn(1, 16, 64, 64)
    conditioning = torch.randn(1, text_tokens, 24)
    mask = torch.ones(1, text_tokens, dtype=torch.int32)
    mask[:, 73:] = 0
    time = torch.tensor([0.6])
    packed = sample.reshape(1, 16, 32, 2, 32, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, 1024, 64)
    with torch.inference_mode():
        expected = original(
            packed,
            [(1, 32, 32)],
            encoder_hidden_states=conditioning,
            encoder_hidden_states_mask=mask,
            timestep=time,
            return_dict=False,
        )[0]
        expected = (
            expected.reshape(1, 32, 32, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape_as(sample)
        )
        actual = exported(sample, conditioning, mask, time)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("text_tokens", [80, 256])
def test_masked_text_hidden_index_matches_upstream(text_tokens):
    import torch
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    from families.nucleus_image.graph import TextGraph

    torch.manual_seed(98)
    config = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=9,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
    )
    config._attn_implementation = "eager"
    model = Qwen3VLTextModel(config).eval()
    ids = torch.randint(3, 40, (1, text_tokens), dtype=torch.int32)
    mask = torch.ones_like(ids)
    mask[:, 73:] = 0
    ids[:, 73:] = 0
    with torch.inference_mode():
        expected = model(
            input_ids=ids.long(),
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-8]
        actual = TextGraph(model)(ids, mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_image_decoder_lowering_matches_upstream():
    import copy
    import torch
    from diffusers import AutoencoderKLQwenImage
    from families.nucleus_image.graph import DecodeGraph

    torch.manual_seed(99)
    model = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1] * 16,
        latents_std=[0.8] * 16,
    ).eval()
    exported = DecodeGraph(copy.deepcopy(model))
    latent = torch.randn(1, 16, 4, 4)
    with torch.inference_mode():
        expected = model.decode(latent[:, :, None] * 0.8 + 0.1, return_dict=False)[0][:, :, 0]
        expected = (expected / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)
        actual = exported(latent)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
