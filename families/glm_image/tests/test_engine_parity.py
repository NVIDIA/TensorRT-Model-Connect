# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Component-level TensorRT vs PyTorch parity tests for GLM-Image.

Builds tiny FP32 engines for all four GLM-Image sub-models (AR LLM with 3D M-RoPE
prefill+decode, ByT5 encoder, DiT denoiser with prior_token_drop=0/1 and dynamic
glyph length, AutoencoderKL VAE decoder) and compares them directly against the
official ``transformers`` and ``diffusers`` modules with TF32 disabled.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from families.glm_image.config import ArTextConfig, ByT5Config, DitConfig, VaeConfig


def _run_trt_engine(plan_bytes: bytes, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    assert engine is not None
    context = engine.create_execution_context()

    # Map TRT dtypes to torch dtypes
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
def test_ar_decoder_prefill_and_decode_fp32_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from transformers.models.glm_image.configuration_glm_image import (
        GlmImageConfig,
        GlmImageTextConfig,
    )
    from transformers.models.glm_image.modeling_glm_image import GlmImageForConditionalGeneration

    from families.glm_image.ar_builder import build_ar_decoder_plan
    from families.glm_image.trt_ops import MASKED_SCORE

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(7)
        hf_text = GlmImageTextConfig(
            vocab_size=128,
            vision_vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rms_norm_eps=1e-5,
            pad_token_id=127,
            eos_token_id=63,
            attention_bias=True,
            rope_parameters={
                "rope_theta": 10000.0,
                "rope_type": "default",
                "mrope_section": [2, 3, 3],
                "partial_rotary_factor": 1.0,
            },
        )
        hf_cfg = GlmImageConfig(
            text_config=hf_text,
            image_start_token_id=62,
            image_end_token_id=63,
            image_token_id=126,
        )
        ref = GlmImageForConditionalGeneration(hf_cfg).eval().cuda()

        ar_cfg = ArTextConfig(
            vocab_size=128,
            vision_vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            mrope_section=(2, 3, 3),
            attention_bias=True,
            image_start_token_id=62,
            image_end_token_id=63,
            eos_token_id=63,
            pad_token_id=127,
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        build_ar_decoder_plan(
            ar_cfg, dict(weights), buf, precision="fp32", max_seq_len=32, verbose=False
        )
        plan = buf.getvalue()

        # Prefill (S=5) + 1 decode step with distinct 3D M-RoPE position (5, 7, 9).
        prompt_ids = torch.tensor([[10, 20, 30, 40, 62]], dtype=torch.long, device="cuda")
        pos_prefill = torch.arange(5, device="cuda").view(1, 1, 5).expand(3, 1, 5)
        with torch.no_grad():
            out_prefill = ref(input_ids=prompt_ids, position_ids=pos_prefill, use_cache=True)
            ref_logits_0 = out_prefill.logits[0, -1].cpu().numpy()

            next_id = torch.tensor([[12]], dtype=torch.long, device="cuda")
            pos_dec = torch.tensor([[[5]], [[7]], [[9]]], dtype=torch.long, device="cuda")
            out_dec = ref(
                input_ids=next_id,
                position_ids=pos_dec,
                past_key_values=out_prefill.past_key_values,
                use_cache=True,
            )
            ref_logits_1 = out_dec.logits[0, -1].cpu().numpy()

        inv_freq = 1.0 / (10000.0 ** (np.arange(0, 16, 2, dtype=np.float64) / 16.0))

        def mrope(positions: list[tuple[int, int, int]]):
            cos_rows, sin_rows = [], []
            for t, h, w in positions:
                coords = [t] * 2 + [h] * 3 + [w] * 3
                angles = np.array(coords, dtype=np.float64) * inv_freq
                cos_rows.append(np.cos(angles).astype(np.float32))
                sin_rows.append(np.sin(angles).astype(np.float32))
            return np.stack(cos_rows, axis=0), np.stack(sin_rows, axis=0)

        emb_w = weights["model.language_model.embed_tokens.weight"]
        cos0, sin0 = mrope([(i, i, i) for i in range(5)])
        mask0 = np.full((1, 1, 5, 6), MASKED_SCORE, dtype=np.float32)
        for r in range(5):
            mask0[0, 0, r, 1 : r + 2] = 0.0
        trt_in0 = {
            "inputs_embeds": emb_w[prompt_ids[0].cpu().numpy()],
            "rotary_cos": cos0,
            "rotary_sin": sin0,
            "attn_mask": mask0,
            "past_key_0": np.zeros((1, 2, 16), dtype=np.float32),
            "past_value_0": np.zeros((1, 2, 16), dtype=np.float32),
            "past_key_1": np.zeros((1, 2, 16), dtype=np.float32),
            "past_value_1": np.zeros((1, 2, 16), dtype=np.float32),
        }
        trt_out0 = _run_trt_engine(plan, trt_in0)
        assert np.max(np.abs(trt_out0["logits"][0] - ref_logits_0)) < 1e-4

        cos1, sin1 = mrope([(5, 7, 9)])
        trt_in1 = {
            "inputs_embeds": emb_w[[12]],
            "rotary_cos": cos1,
            "rotary_sin": sin1,
            "attn_mask": np.zeros((1, 1, 1, 6), dtype=np.float32),
            "past_key_0": trt_out0["present_key_0"],
            "past_value_0": trt_out0["present_value_0"],
            "past_key_1": trt_out0["present_key_1"],
            "past_value_1": trt_out0["present_value_1"],
        }
        trt_out1 = _run_trt_engine(plan, trt_in1)
        assert np.max(np.abs(trt_out1["logits"][0] - ref_logits_1)) < 1e-4
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_byt5_encoder_fp32_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from transformers import T5Config, T5EncoderModel
    from transformers.models.t5.modeling_t5 import T5Attention

    from families.glm_image.byt5_builder import build_byt5_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(11)
        t5_hf = T5Config(
            vocab_size=384,
            d_model=64,
            d_kv=16,
            d_ff=128,
            num_layers=2,
            num_heads=4,
            relative_attention_num_buckets=32,
            relative_attention_max_distance=128,
            layer_norm_epsilon=1e-6,
            feed_forward_proj="gated-gelu",
            dense_act_fn="gelu_new",
            is_gated_act=True,
            dropout_rate=0.0,
            pad_token_id=0,
            eos_token_id=1,
        )
        ref = T5EncoderModel(t5_hf).eval().cuda()
        cfg = ByT5Config(
            vocab_size=384,
            d_model=64,
            d_kv=16,
            d_ff=128,
            num_layers=2,
            num_heads=4,
            relative_attention_num_buckets=32,
            relative_attention_max_distance=128,
            layer_norm_epsilon=1e-6,
            pad_token_id=0,
            eos_token_id=1,
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        build_byt5_plan(cfg, dict(weights), buf, max_seq_len=32, verbose=False)
        plan = buf.getvalue()

        for seq_len in (1, 7):
            ids = torch.randint(3, 120, (1, seq_len), dtype=torch.long, device="cuda")
            ids[0, -1] = 1
            with torch.no_grad():
                ref_out = ref(input_ids=ids).last_hidden_state.cpu().numpy()
            rel = torch.arange(seq_len)[None, :] - torch.arange(seq_len)[:, None]
            buckets = (
                T5Attention._relative_position_bucket(
                    rel, bidirectional=True, num_buckets=32, max_distance=128
                )
                .numpy()
                .astype(np.int32)
            )
            trt_out = _run_trt_engine(
                plan,
                {"input_ids": ids.cpu().numpy().astype(np.int32), "relative_buckets": buckets},
            )["hidden_states"]
            assert np.max(np.abs(trt_out - ref_out)) < 1e-4
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_dit_denoiser_fp32_parity_and_prior_drop() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from diffusers.models.transformers.transformer_glm_image import GlmImageTransformer2DModel

    from families.glm_image.dit_builder import build_dit_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(19)
        ref = (
            GlmImageTransformer2DModel(
                patch_size=2,
                in_channels=4,
                out_channels=4,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=4,
                text_embed_dim=32,
                time_embed_dim=32,
                condition_dim=16,
                prior_vq_quantizer_codebook_size=64,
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
            prior_vq_quantizer_codebook_size=64,
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        build_dit_plan(
            cfg,
            dict(weights),
            buf,
            precision="fp32",
            latent_height=8,
            latent_width=8,
            max_glyph_seq_len=16,
            verbose=False,
        )
        plan = buf.getvalue()

        latents = torch.randn(1, 4, 8, 8, device="cuda", dtype=torch.float32)
        prior_ids = torch.randint(0, 64, (1, 16), device="cuda", dtype=torch.long)
        timestep = torch.tensor([499.0], device="cuda", dtype=torch.float32)
        target_size = torch.tensor([[64.0, 64.0]], device="cuda", dtype=torch.float32)
        crop_coords = torch.tensor([[0.0, 0.0]], device="cuda", dtype=torch.float32)

        enc_5 = torch.randn(1, 5, 32, device="cuda", dtype=torch.float32)
        enc_1 = torch.randn(1, 1, 32, device="cuda", dtype=torch.float32)
        outputs_by_case = {}
        # Vary prior_token_drop independently of glyph length, plus a separate dynamic-length case.
        for label, drop_flag, enc in (
            ("len5_keep", False, enc_5),
            ("len5_drop", True, enc_5),
            ("len1_drop", True, enc_1),
        ):
            drop_mask = torch.full_like(prior_ids, drop_flag, dtype=torch.bool)
            with torch.no_grad():
                ref_v = (
                    ref(
                        hidden_states=latents,
                        encoder_hidden_states=enc,
                        prior_token_id=prior_ids,
                        prior_token_drop=drop_mask,
                        timestep=timestep,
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
                    "prior_token_id": prior_ids.cpu().numpy().astype(np.int32),
                    "prior_token_drop": np.array([1 if drop_flag else 0], dtype=np.int32),
                    "timestep": timestep.cpu().numpy(),
                    "target_size": target_size.cpu().numpy(),
                    "crop_coords": crop_coords.cpu().numpy(),
                },
            )["velocity"]
            assert np.max(np.abs(trt_v - ref_v)) < 1e-4
            outputs_by_case[label] = trt_v
        assert np.max(np.abs(outputs_by_case["len5_keep"] - outputs_by_case["len5_drop"])) > 1e-2
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_vae_decoder_fp32_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from diffusers import AutoencoderKL

    from families.glm_image.vae_builder import build_vae_decoder_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tf32_state = _no_tf32()
    try:
        torch.manual_seed(23)
        latents_mean = [0.1, -0.2, 0.3, -0.4]
        latents_std = [1.5, 2.0, 0.8, 1.2]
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
                latents_mean=latents_mean,
                latents_std=latents_std,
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
            latents_mean=tuple(latents_mean),
            latents_std=tuple(latents_std),
        )
        weights = {k: v.detach().cpu().float().numpy() for k, v in ref.state_dict().items()}
        buf = io.BytesIO()
        build_vae_decoder_plan(
            cfg, dict(weights), buf, latent_height=8, latent_width=8, verbose=False
        )
        plan = buf.getvalue()

        latents = torch.randn(1, 4, 8, 8, device="cuda", dtype=torch.float32)
        mean_t = torch.tensor(latents_mean, device="cuda").view(1, 4, 1, 1)
        std_t = torch.tensor(latents_std, device="cuda").view(1, 4, 1, 1)
        with torch.no_grad():
            ref_img = ref.decode(latents * std_t + mean_t, return_dict=False)[0].cpu().numpy()
        trt_img = _run_trt_engine(plan, {"latents": latents.cpu().numpy()})["image"]
        assert np.max(np.abs(trt_img - ref_img)) < 1e-4
    finally:
        _restore_tf32(tf32_state)


@pytest.mark.gpu
@pytest.mark.trt
def test_gelu_tanh_bf16_large_magnitude_stays_finite() -> None:
    """Regression guard: computing gelu_tanh x^3 in FP32 prevents overflow on large BF16 activations."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from families.glm_image import trt_ops

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    graph = trt_ops.create_graph(verbose=False, compute=trt_ops.BF16)
    inp = graph.network.add_input("x", trt_ops.FP32, (1, 10))
    y = trt_ops.cast(
        graph, trt_ops.gelu_tanh(graph, trt_ops.cast(graph, inp, trt_ops.BF16)), trt_ops.FP32
    )
    y.name = "y"
    graph.network.mark_output(y)
    plan = bytes(trt_ops.serialize(graph, "gelu_tanh_test"))

    # Separate output-saturation cases (±1e14, whose cube overflows both BF16 and FP32) from
    # moderate-input polynomial precision checks (indices 2..8).
    vals = np.array(
        [[-1e14, -50.0, -1.35, -0.85, -0.35, 0.35, 0.85, 1.35, 50.0, 1e14]], dtype=np.float32
    )
    out = _run_trt_engine(plan, {"x": vals})["y"]
    x_q = torch.from_numpy(vals).to(torch.bfloat16).float()
    expected = torch.nn.functional.gelu(x_q, approximate="tanh").numpy()
    assert np.all(np.isfinite(out))
    # Moderate entries must stay within BF16 output quantization (< 0.006) rather than BF16 cube drift.
    # Also verify a pure-BF16 polynomial evaluation drifts beyond the threshold so this test catches regressions.
    x_bf = torch.from_numpy(vals[:, 2:8]).to(torch.bfloat16)
    c_bf = torch.tensor(0.044715, dtype=torch.bfloat16)
    k_bf = torch.tensor(0.7978845608, dtype=torch.bfloat16)
    bf16_poly = (
        (
            torch.tensor(0.5, dtype=torch.bfloat16)
            * x_bf
            * (
                torch.tensor(1.0, dtype=torch.bfloat16)
                + torch.tanh(k_bf * (x_bf + c_bf * x_bf * x_bf * x_bf))
            )
        )
        .float()
        .numpy()
    )
    assert np.max(np.abs(out[:, 2:8] - expected[:, 2:8])) < 0.006
    assert np.max(np.abs(bf16_poly - expected[:, 2:8])) >= 0.006 or np.max(
        np.abs(out[:, 2:8] - expected[:, 2:8])
    ) < np.max(np.abs(bf16_poly - expected[:, 2:8]))
    assert out[0, 0] == 0.0
    assert abs(out[0, -1] - expected[0, -1]) / abs(expected[0, -1]) < 0.01
