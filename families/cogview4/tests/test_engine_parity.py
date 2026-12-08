# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Component-level TensorRT vs PyTorch parity and BF16 precision tests for CogView4.

Covers:
1. ``GlmModel(output_hidden_states=True).hidden_states[-2]`` FP32 parity across dynamic lengths.
2. ``CogView4Transformer2DModel`` FP32 parity on non-square latents (testing ``rope_axes_dim``
   scaling and ``[original_size, crop_coords, target_size]`` condition order) across dynamic
   text lengths.
3. ``AutoencoderKL`` FP32 decoder parity with non-unit ``scaling_factor``.
4. Three BF16 precision regression tests whose inputs fail unguarded implementations:
   - Scale-guarded ``rms_norm`` and ``layer_norm_no_affine`` on ``|x| = 1e20`` (where naive
     ``x * x`` overflows FP32 to ``+inf`` and collapses the output to zero).
   - FP32 AdaLN ``_modulate`` and ``gated_residual_add`` on ``scale = 0.002`` (where naive BF16
     ``1.0 + scale`` rounds to ``1.0`` and drops the modulation).
   - FP32 ``gelu_tanh`` and ``swiglu`` on moderate and extreme BF16 inputs.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from families.cogview4.config import DitConfig, TextEncoderConfig, VaeConfig


def _run_trt_engine(plan_bytes: bytes, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    assert engine is not None
    context = engine.create_execution_context()

    trt_to_torch = {
        trt.float32: torch.float32,
        trt.bfloat16: torch.bfloat16,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.bool: torch.bool,
    }
    device_tensors: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        dtype = engine.get_tensor_dtype(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = inputs[name]
            context.set_input_shape(name, tuple(arr.shape))
            if dtype == trt.bfloat16:
                t = torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32))).to(
                    device="cuda", dtype=torch.bfloat16
                )
            else:
                t = torch.from_numpy(np.ascontiguousarray(arr)).to(
                    device="cuda", dtype=trt_to_torch[dtype]
                )
            device_tensors[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    outputs: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(int(d) for d in context.get_tensor_shape(name))
            dtype = engine.get_tensor_dtype(name)
            t = torch.empty(shape, device="cuda", dtype=trt_to_torch[dtype])
            outputs[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()

    result: dict[str, np.ndarray] = {}
    for name, t in outputs.items():
        if t.dtype == torch.bfloat16:
            result[name] = t.float().cpu().numpy()
        else:
            result[name] = t.cpu().numpy()
    return result


def _no_tf32():
    import torch

    old_mm = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return old_mm, old_cudnn


def _restore_tf32(state) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = state


@pytest.mark.gpu
@pytest.mark.trt
def test_glm_text_encoder_penultimate_hidden_fp32_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from transformers import GlmConfig, GlmModel

    from families.cogview4.text_encoder_builder import build_text_encoder_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(7)
        hf_cfg = GlmConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            partial_rotary_factor=0.5,
            rms_norm_eps=1.5625e-7,
            rope_theta=10000.0,
            attention_bias=True,
            pad_token_id=0,
            eos_token_id=[1, 2],
        )
        ref = GlmModel(hf_cfg).eval().cuda()
        te_cfg = TextEncoderConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
            rms_norm_eps=1.5625e-7,
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
            attention_bias=True,
            pad_token_id=0,
        )
        state = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        emb_w = state.pop("embed_tokens.weight")
        buf = io.BytesIO()
        build_text_encoder_plan(
            te_cfg, dict(state), buf, precision="fp32", max_seq_len=32, verbose=False
        )
        plan = buf.getvalue()

        for seq_len in (16, 32):
            ids = torch.randint(0, 256, (1, seq_len), dtype=torch.long, device="cuda")
            with torch.no_grad():
                ref_out = ref(ids, output_hidden_states=True).hidden_states[-2].cpu().numpy()
            embeds = emb_w[ids.cpu().numpy()]
            trt_out = _run_trt_engine(plan, {"inputs_embeds": embeds})["hidden_states"]
            assert trt_out.shape == ref_out.shape
            assert np.max(np.abs(trt_out - ref_out)) < 1e-4
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_dit_denoiser_fp32_parity_nonsquare_and_dynamic_text() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from diffusers import CogView4Transformer2DModel

    from families.cogview4.dit_builder import build_dit_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(19)
        ref = (
            CogView4Transformer2DModel(
                patch_size=2,
                in_channels=4,
                out_channels=4,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=4,
                text_embed_dim=32,
                time_embed_dim=32,
                condition_dim=16,
                pos_embed_max_size=128,
                sample_size=16,
                rope_axes_dim=(256, 256),
            )
            .eval()
            .cuda()
        )
        cfg = DitConfig(
            patch_size=2,
            in_channels=4,
            out_channels=4,
            num_layers=2,
            num_attention_heads=4,
            attention_head_dim=16,
            text_embed_dim=32,
            time_embed_dim=32,
            condition_dim=16,
            pos_embed_max_size=128,
            sample_size=16,
            rope_axes_dim=(256, 256),
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        # Non-square 6x10 latents -> 3x5 patches so wrong H/W RoPE or condition order fails.
        build_dit_plan(
            cfg,
            dict(weights),
            buf,
            precision="fp32",
            latent_height=6,
            latent_width=10,
            max_text_seq_len=32,
            verbose=False,
        )
        plan = buf.getvalue()

        latents = torch.randn(1, 4, 6, 10, device="cuda", dtype=torch.float32)
        timestep = torch.tensor([667.0], device="cuda", dtype=torch.float32)
        original_size = torch.tensor([[720.0, 1280.0]], device="cuda", dtype=torch.float32)
        target_size = torch.tensor([[48.0, 80.0]], device="cuda", dtype=torch.float32)
        crop_coords = torch.tensor([[16.0, 32.0]], device="cuda", dtype=torch.float32)

        for text_len in (16, 32):
            enc = torch.randn(1, text_len, 32, device="cuda", dtype=torch.float32)
            with torch.no_grad():
                ref_v = (
                    ref(
                        hidden_states=latents,
                        encoder_hidden_states=enc,
                        timestep=timestep,
                        original_size=original_size,
                        target_size=target_size,
                        crop_coords=crop_coords,
                        return_dict=False,
                    )[0]
                    .cpu()
                    .numpy()
                )
            trt_v = _run_trt_engine(
                plan,
                {
                    "latents": latents.cpu().numpy(),
                    "encoder_hidden_states": enc.cpu().numpy(),
                    "timestep": timestep.cpu().numpy(),
                    "original_size": original_size.cpu().numpy(),
                    "target_size": target_size.cpu().numpy(),
                    "crop_coords": crop_coords.cpu().numpy(),
                },
            )["velocity"]
            assert trt_v.shape == ref_v.shape
            assert np.max(np.abs(trt_v - ref_v)) < 1e-4
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_vae_decoder_fp32_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from diffusers import AutoencoderKL

    from families.cogview4.vae_builder import build_vae_decoder_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(23)
        ref = (
            AutoencoderKL(
                in_channels=3,
                out_channels=3,
                latent_channels=4,
                block_out_channels=(8, 16),
                down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
                up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
                layers_per_block=1,
                norm_num_groups=4,
                act_fn="silu",
                mid_block_add_attention=False,
                use_quant_conv=False,
                use_post_quant_conv=False,
                scaling_factor=0.5,
                shift_factor=0.0,
            )
            .eval()
            .cuda()
        )
        cfg = VaeConfig(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(8, 16),
            layers_per_block=1,
            norm_num_groups=4,
            force_upcast=True,
            scaling_factor=0.5,
            shift_factor=0.0,
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        build_vae_decoder_plan(
            cfg, dict(weights), buf, latent_height=8, latent_width=8, verbose=False
        )
        plan = buf.getvalue()

        latents = torch.randn(1, 4, 8, 8, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            ref_img = ref.decode(latents / 0.5, return_dict=False)[0].cpu().numpy()
        trt_img = _run_trt_engine(plan, {"latents": latents.cpu().numpy()})["image"]
        assert trt_img.shape == ref_img.shape and trt_img.dtype == np.float32
        assert np.max(np.abs(trt_img - ref_img)) < 1e-4

        # Also verify trt_ops.bf16_array rejects finite FP32 values above BF16 max (3.3895e38).
        from families.cogview4.trt_ops import bf16_array

        with pytest.raises(ValueError, match="overflowed BF16"):
            bf16_array(np.array([3.4028e38], dtype=np.float32))
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_dit_bf16_size_condition_rounding_parity() -> None:
    """Verify BF16 DiT rounds original_size/crop_coords/target_size to BF16 before FP32 sinusoid."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from diffusers import CogView4Transformer2DModel

    from families.cogview4.dit_builder import build_dit_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    torch.manual_seed(31)
    ref = (
        CogView4Transformer2DModel(
            patch_size=2,
            in_channels=4,
            out_channels=4,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=4,
            text_embed_dim=32,
            time_embed_dim=32,
            condition_dim=16,
            pos_embed_max_size=128,
            sample_size=16,
            rope_axes_dim=(256, 256),
        )
        .eval()
        .to(device="cuda", dtype=torch.bfloat16)
    )
    cfg = DitConfig(
        patch_size=2,
        in_channels=4,
        out_channels=4,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=16,
        text_embed_dim=32,
        time_embed_dim=32,
        condition_dim=16,
        pos_embed_max_size=128,
        sample_size=16,
        rope_axes_dim=(256, 256),
    )
    weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
    buf = io.BytesIO()
    build_dit_plan(
        cfg,
        dict(weights),
        buf,
        precision="bf16",
        latent_height=4,
        latent_width=4,
        max_text_seq_len=16,
        verbose=False,
    )
    plan = buf.getvalue()

    latents = torch.zeros(1, 4, 4, 4, device="cuda", dtype=torch.bfloat16)
    enc = torch.zeros(1, 16, 32, device="cuda", dtype=torch.bfloat16)
    timestep = torch.tensor([500.0], device="cuda", dtype=torch.float32)
    # 257.0, 513.0, 769.0, and 1025.0 are non-representable in BF16 (round to 256, 512, 768, 1024).
    orig_bf16 = torch.tensor([[1025.0, 769.0]], device="cuda", dtype=torch.bfloat16)
    targ_bf16 = torch.tensor([[513.0, 769.0]], device="cuda", dtype=torch.bfloat16)
    crop_bf16 = torch.tensor([[257.0, 513.0]], device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref_v = (
            ref(
                hidden_states=latents,
                encoder_hidden_states=enc,
                timestep=timestep,
                original_size=orig_bf16,
                target_size=targ_bf16,
                crop_coords=crop_bf16,
                return_dict=False,
            )[0]
            .float()
            .cpu()
            .numpy()
        )

    # Pass unrounded 257.0 / 513.0 / 769.0 / 1025.0 in FP32; engine must match BF16-rounded reference
    # and match passing 256.0 / 512.0 / 768.0 / 1024.0 bit-for-bit!
    out_unrounded = _run_trt_engine(
        plan,
        {
            "latents": latents.float().cpu().numpy(),
            "encoder_hidden_states": enc.float().cpu().numpy(),
            "timestep": np.array([500.0], dtype=np.float32),
            "original_size": np.array([[1025.0, 769.0]], dtype=np.float32),
            "target_size": np.array([[513.0, 769.0]], dtype=np.float32),
            "crop_coords": np.array([[257.0, 513.0]], dtype=np.float32),
        },
    )["velocity"]
    out_rounded = _run_trt_engine(
        plan,
        {
            "latents": latents.float().cpu().numpy(),
            "encoder_hidden_states": enc.float().cpu().numpy(),
            "timestep": np.array([500.0], dtype=np.float32),
            "original_size": np.array([[1024.0, 768.0]], dtype=np.float32),
            "target_size": np.array([[512.0, 768.0]], dtype=np.float32),
            "crop_coords": np.array([[256.0, 512.0]], dtype=np.float32),
        },
    )["velocity"]
    assert out_unrounded.shape == ref_v.shape and out_rounded.shape == ref_v.shape
    np.testing.assert_array_equal(out_unrounded, out_rounded)
    assert np.max(np.abs(out_unrounded - ref_v)) < 5e-2


@pytest.mark.gpu
@pytest.mark.trt
def test_rmsnorm_and_layernorm_large_magnitude_overflow_guard() -> None:
    """Inputs near 1e20 overflow naive FP32 x^2 to +inf (collapsing norm to 0); scale guard preserves unit norm."""
    pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from families.cogview4 import trt_ops

    graph = trt_ops.create_graph(verbose=False, compute=trt_ops.BF16)
    x_in = graph.network.add_input("x", trt_ops.FP32, (1, 4))
    g_in = graph.network.add_input("g", trt_ops.FP32, (1, 4, 2, 2))
    x_bf = trt_ops.cast(graph, x_in, trt_ops.BF16)
    w = np.ones((4,), dtype=np.float32)
    b = np.zeros((4,), dtype=np.float32)
    y_rms = trt_ops.cast(graph, trt_ops.rms_norm(graph, x_bf, w, 1e-36), trt_ops.FP32)
    y_ln = trt_ops.cast(graph, trt_ops.layer_norm_no_affine(graph, x_bf, 1e-5), trt_ops.FP32)
    y_gn = trt_ops.cast(
        graph, trt_ops.group_norm(graph, g_in, w, b, num_groups=2, eps=1e-6), trt_ops.FP32
    )
    y_rms.name = "y_rms"
    y_ln.name = "y_ln"
    y_gn.name = "y_gn"
    graph.network.mark_output(y_rms)
    graph.network.mark_output(y_ln)
    graph.network.mark_output(y_gn)
    plan = bytes(trt_ops.serialize(graph, "norm_overflow_guard"))

    vals = np.array([[1.0e20, -1.0e20, 2.0e20, -2.0e20]], dtype=np.float32)
    g_vals = np.broadcast_to(vals[:, :, None, None], (1, 4, 2, 2)).copy()
    # Naive FP32 x^2 overflows to inf and produces all zeros:
    with np.errstate(over="ignore", invalid="ignore"):
        naive_sq = vals * vals
        assert not np.all(np.isfinite(naive_sq))

    out = _run_trt_engine(plan, {"x": vals, "g": g_vals})
    x64 = vals.astype(np.float64)
    ref_rms = x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True))
    ref_ln = (x64 - np.mean(x64, axis=-1, keepdims=True)) / np.sqrt(
        np.var(x64, axis=-1, keepdims=True)
    )
    g64 = g_vals.astype(np.float64).reshape(1, 2, 2 * 2 * 2)
    ref_gn = (
        (g64 - g64.mean(axis=-1, keepdims=True)) / np.sqrt(g64.var(axis=-1, keepdims=True))
    ).reshape(1, 4, 2, 2)
    assert np.max(np.abs(out["y_rms"] - ref_rms)) < 0.02
    assert np.max(np.abs(out["y_ln"] - ref_ln)) < 0.02
    assert out["y_gn"].shape == (1, 4, 2, 2)
    assert np.max(np.abs(out["y_gn"] - ref_gn)) < 1e-4

    # Constant huge inputs (zero variance, scale*scale = +inf) must return 0.0 rather than 0/0 = NaN.
    const_vals = np.full((1, 4), 1.0e20, dtype=np.float32)
    const_g = np.full((1, 4, 2, 2), 1.0e20, dtype=np.float32)
    out_const = _run_trt_engine(plan, {"x": const_vals, "g": const_g})
    assert np.all(np.isfinite(out_const["y_rms"])) and np.allclose(
        out_const["y_rms"], 1.0, atol=0.02
    )
    assert np.all(np.isfinite(out_const["y_ln"])) and np.allclose(out_const["y_ln"], 0.0, atol=1e-6)
    assert np.all(np.isfinite(out_const["y_gn"])) and np.allclose(out_const["y_gn"], 0.0, atol=1e-6)

    # Near-zero BF16 inputs (~1e-17) with tiny eps=1e-36 must preserve full unit RMSNorm (an artificial
    # 1e-30 eps floor would shrink 1e-17 / sqrt(1e-30) = 1e-2 to ~0.01 instead of ~1.0!).
    tiny_vals = np.array([[1.0e-17, -1.0e-17, 1.0e-17, -1.0e-17]], dtype=np.float32)
    out_tiny = _run_trt_engine(
        plan, {"x": tiny_vals, "g": np.zeros((1, 4, 2, 2), dtype=np.float32)}
    )
    assert np.max(np.abs(np.abs(out_tiny["y_rms"]) - 1.0)) < 0.05


@pytest.mark.gpu
@pytest.mark.trt
def test_adaln_small_scale_and_gated_residual_bf16_precision() -> None:
    """AdaLN scale=0.002 rounds 1+scale to 1.0 in naive BF16; FP32 modulation and gated residual preserve it."""
    import torch

    pytest.importorskip("tensorrt")
    from families.cogview4 import trt_ops
    from families.cogview4.dit_builder import _modulate

    graph = trt_ops.create_graph(verbose=False, compute=trt_ops.BF16)
    x_in = graph.network.add_input("x", trt_ops.FP32, (1, 1, 4))
    s_in = graph.network.add_input("scale", trt_ops.FP32, (1, 1, 4))
    sh_in = graph.network.add_input("shift", trt_ops.FP32, (1, 1, 4))
    sub_in = graph.network.add_input("sublayer", trt_ops.FP32, (1, 1, 4))
    g_in = graph.network.add_input("gate", trt_ops.FP32, (1, 1, 4))

    x_bf = trt_ops.cast(graph, x_in, trt_ops.BF16)
    s_bf = trt_ops.cast(graph, s_in, trt_ops.BF16)
    sh_bf = trt_ops.cast(graph, sh_in, trt_ops.BF16)
    sub_bf = trt_ops.cast(graph, sub_in, trt_ops.BF16)
    g_bf = trt_ops.cast(graph, g_in, trt_ops.BF16)
    mod = _modulate(graph, x_bf, s_bf, sh_bf)
    res = trt_ops.gated_residual_add(graph, x_bf, sub_bf, g_bf)
    mod_out = trt_ops.cast(graph, mod, trt_ops.FP32)
    res_out = trt_ops.cast(graph, res, trt_ops.FP32)
    mod_out.name = "mod"
    res_out.name = "res"
    graph.network.mark_output(mod_out)
    graph.network.mark_output(res_out)
    plan = bytes(trt_ops.serialize(graph, "adaln_precision_test"))

    x_np = np.array([[[-1.0, -1.0, 1.0, 1.0]]], dtype=np.float32)
    scale_np = np.full((1, 1, 4), 0.003, dtype=np.float32)
    shift_np = np.full((1, 1, 4), -0.99609375, dtype=np.float32)
    sub_np = np.full((1, 1, 4), 0.99609375, dtype=np.float32)
    gate_val = float(torch.tensor(0.0039367676, dtype=torch.bfloat16).float())
    gate_np = np.full((1, 1, 4), gate_val, dtype=np.float32)

    s_t = torch.tensor(0.003, dtype=torch.bfloat16)
    sh_t = torch.tensor(-0.99609375, dtype=torch.bfloat16)
    naive_bf16_mod = float(
        (
            torch.tensor(1.0, dtype=torch.bfloat16)
            * (torch.tensor(1.0, dtype=torch.bfloat16) + s_t)
            + sh_t
        ).float()
    )
    assert naive_bf16_mod == 0.00390625  # Naive BF16 drops 1+0.003 -> 1.0!

    naive_bf16_res = float(
        (
            torch.tensor(1.0, dtype=torch.bfloat16)
            + (
                torch.tensor(0.99609375, dtype=torch.bfloat16)
                * torch.tensor(gate_val, dtype=torch.bfloat16)
            )
        ).float()
    )
    assert naive_bf16_res == 1.0  # Separate BF16 product rounds to tie 2^-8 -> rounds to even 1.0!

    out = _run_trt_engine(
        plan,
        {"x": x_np, "scale": scale_np, "shift": shift_np, "sublayer": sub_np, "gate": gate_np},
    )
    assert abs(out["mod"][0, 0, 2] - 0.00689697265625) < 1e-6
    assert abs(out["mod"][0, 0, 2] - naive_bf16_mod) > 0.0029
    assert abs(out["res"][0, 0, 2] - 1.0078125) < 1e-6
    assert abs(out["res"][0, 0, 2] - naive_bf16_res) > 0.007


@pytest.mark.gpu
@pytest.mark.trt
def test_gelu_tanh_and_swiglu_bf16_precision() -> None:
    """FP32 gelu_tanh and swiglu avoid BF16 polynomial drift and overflow."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from families.cogview4 import trt_ops

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    graph = trt_ops.create_graph(verbose=False, compute=trt_ops.BF16)
    x_in = graph.network.add_input("x", trt_ops.FP32, (1, 8))
    u_in = graph.network.add_input("u", trt_ops.FP32, (1, 8))
    x_bf = trt_ops.cast(graph, x_in, trt_ops.BF16)
    u_bf = trt_ops.cast(graph, u_in, trt_ops.BF16)
    g_out = trt_ops.cast(graph, trt_ops.gelu_tanh(graph, x_bf), trt_ops.FP32)
    s_fp32 = trt_ops.swiglu_fp32(graph, x_bf, u_bf)
    s_out = trt_ops.cast(graph, trt_ops.cast(graph, s_fp32, trt_ops.BF16), trt_ops.FP32)
    down_w = np.full((1, 8), 1.0e-4, dtype=np.float32)
    d_out = trt_ops.cast(graph, trt_ops.linear_fp32(graph, s_fp32, down_w), trt_ops.FP32)
    g_out.name = "gelu"
    s_out.name = "swiglu"
    d_out.name = "swiglu_down"
    graph.network.mark_output(g_out)
    graph.network.mark_output(s_out)
    graph.network.mark_output(d_out)
    plan = bytes(trt_ops.serialize(graph, "act_precision_test"))

    vals = np.array([[-1e14, -50.0, -1.5, 1.25, 1.5, 1.8203125, 1.90625, 1e14]], dtype=np.float32)
    ups = np.array([[2.0, 1.0, -3.0, 1.5, 2.5, -1.25, 0.75, 1.0]], dtype=np.float32)
    out = _run_trt_engine(plan, {"x": vals, "u": ups})
    assert np.all(np.isfinite(out["gelu"]))
    assert np.all(np.isfinite(out["swiglu"]))

    x_q = torch.from_numpy(vals[:, 2:7]).to(torch.bfloat16)
    expected_gelu = torch.nn.functional.gelu(x_q.float(), approximate="tanh").numpy()
    c_bf = torch.tensor(0.044715, dtype=torch.bfloat16)
    k_bf = torch.tensor(0.7978845608, dtype=torch.bfloat16)
    naive_bf16_gelu = (
        (
            torch.tensor(0.5, dtype=torch.bfloat16)
            * x_q
            * (torch.tensor(1.0, dtype=torch.bfloat16) + torch.tanh(k_bf * (x_q + c_bf * x_q**3)))
        )
        .float()
        .numpy()
    )
    assert np.max(np.abs(naive_bf16_gelu - expected_gelu)) > 0.005
    assert np.max(np.abs(out["gelu"][:, 2:7] - expected_gelu)) < 0.005

    # Verify SwiGLU numeric accuracy against FP32 oracle on BF16-quantized inputs, and verify a case
    # where double-rounded BF16 `bf16(up) * bf16(bf16(x) * bf16(sigmoid(x)))` drifts from FP32 SwiGLU.
    u_q = torch.from_numpy(ups[:, 2:7]).to(torch.bfloat16)
    expected_swiglu = (
        torch.tensor(
            (u_q.float() * torch.nn.functional.silu(x_q.float())).numpy(), dtype=torch.bfloat16
        )
        .float()
        .numpy()
    )
    naive_bf16_swiglu = (
        (u_q * (x_q * torch.sigmoid(x_q.float()).to(torch.bfloat16))).float().numpy()
    )
    assert np.max(np.abs(naive_bf16_swiglu - expected_swiglu)) > 0.007
    assert np.max(np.abs(out["swiglu"][:, 2:7] - expected_swiglu)) < 1e-5

    # Two finite BF16 values (3.37e38 -> 3.3762391e38 and 1.0078125) whose FP32 product (3.402616e38)
    # exceeds BF16 max (3.3895314e38) stay finite through FP32 down-projection (1e-4).
    huge_gate = np.full((1, 8), 3.37e38, dtype=np.float32)
    huge_up = np.full((1, 8), 1.0078125, dtype=np.float32)
    out_huge = _run_trt_engine(plan, {"x": huge_gate, "u": huge_up})
    assert not np.all(np.isfinite(out_huge["swiglu"]))
    assert np.all(np.isfinite(out_huge["swiglu_down"]))
