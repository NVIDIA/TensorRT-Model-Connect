# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic TRT engine parity tests for Cohere ASR v2 encoder and decoder graphs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


def _run_trt_plan(plan, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import ml_dtypes
    import tensorrt as trt
    import torch

    dtype_to_torch = {
        trt.float32: torch.float32,
        trt.bfloat16: torch.bfloat16,
        trt.int32: torch.int32,
    }
    dtype_to_np = {
        trt.float32: np.float32,
        trt.bfloat16: ml_dtypes.bfloat16,
        trt.int32: np.int32,
    }

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream()

    buffers: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        dt = engine.get_tensor_dtype(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = np.ascontiguousarray(inputs[name])
            ctx.set_input_shape(name, tuple(arr.shape))
            if dt == trt.bfloat16:
                t = torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16).to("cuda")
            else:
                t = torch.from_numpy(arr).to(dtype=dtype_to_torch[dt], device="cuda")
            buffers[name] = t
            ctx.set_tensor_address(name, t.data_ptr())

    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            dt = engine.get_tensor_dtype(name)
            shape = tuple(ctx.get_tensor_shape(name))
            t = torch.empty(shape, dtype=dtype_to_torch[dt], device="cuda")
            buffers[name] = t
            ctx.set_tensor_address(name, t.data_ptr())

    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    outputs: dict[str, np.ndarray] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            dt = engine.get_tensor_dtype(name)
            t = buffers[name].cpu()
            if dt == trt.bfloat16:
                outputs[name] = t.view(torch.uint16).numpy().view(dtype_to_np[dt])
            else:
                outputs[name] = t.numpy()
    return outputs


@pytest.mark.trt
@covers_variant(precision="bf16")
def test_tiny_encoder_decoder_parity(tmp_path: Path) -> None:
    import torch
    from transformers import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration

    from families.cohere_asr_v2.decoder_builder import build_decoder_engine
    from families.cohere_asr_v2.encoder_builder import build_encoder_engine
    from families.cohere_asr_v2.tests.test_config_weights import write_tiny_checkpoint
    from families.cohere_asr_v2.trt_ops import BF16, FP32
    from families.cohere_asr_v2.weights import load_weights

    spec, _ = write_tiny_checkpoint(tmp_path)
    weights = load_weights(tmp_path, spec)

    hf_cfg = CohereAsrV2Config.from_pretrained(tmp_path, local_files_only=True)
    ref_fp32 = CohereAsrV2ForConditionalGeneration.from_pretrained(
        tmp_path,
        config=hf_cfg,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()

    rng = np.random.default_rng(123)
    # valid_mel=24 -> enc_length=3, physical_mel=25 -> physical enc_frames=4 (straddles stride-8
    # boundary so index 3 is masked in decoder cross-attention).
    valid_mel = 24
    physical_mel = 25
    mel = np.zeros((1, physical_mel, spec.encoder.num_mel_bins), dtype=np.float32)
    mel[:, :valid_mel, :] = rng.standard_normal((1, valid_mel, spec.encoder.num_mel_bins)).astype(
        np.float32
    )
    mask = torch.zeros((1, physical_mel), dtype=torch.bool)
    mask[:, :valid_mel] = True
    prompt = np.array([[290, 7, 4, 5, 9, 14]], dtype=np.int32)
    next_tok = np.array([[42]], dtype=np.int32)

    with torch.inference_mode():
        out1 = ref_fp32(
            input_features=torch.from_numpy(mel),
            attention_mask=mask,
            decoder_input_ids=torch.from_numpy(prompt).long(),
            use_cache=True,
        )
        ref_prefill_logits = out1.logits[:, -1, :].numpy()
        out2 = ref_fp32(
            attention_mask=mask,
            encoder_outputs=(out1.encoder_last_hidden_state,),
            decoder_input_ids=torch.from_numpy(next_tok).long(),
            cache=out1.cache,
            use_cache=True,
        )
        ref_decode_logits = out2.logits[:, -1, :].numpy()

    dec = spec.decoder
    expected_cross_shape = (dec.num_hidden_layers, dec.num_attention_heads, 4, dec.head_dim)
    expected_prefill_kv_shape = (6, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)
    expected_decode_kv_shape = (1, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)

    # Check FP32 graph matches PyTorch FP32 tightly, and BF16 graph matches within BF16 tolerance.
    for compute_dt, atol in ((FP32, 2e-4), (BF16, 2e-2)):
        enc_plan = build_encoder_engine(spec, weights, compute=compute_dt, optimization_level=1)
        dec_plan = build_decoder_engine(spec, weights, compute=compute_dt, optimization_level=1)

        enc_out = _run_trt_plan(
            enc_plan,
            {"input_features": mel, "mel_length": np.array([valid_mel], dtype=np.int32)},
        )
        assert enc_out["cross_k"].shape == expected_cross_shape
        assert enc_out["cross_v"].shape == expected_cross_shape
        assert enc_out["enc_length"].shape == (1,)
        assert int(enc_out["enc_length"][0]) == 3

        cache_shape = (
            spec.max_target_positions,
            dec.num_hidden_layers,
            dec.num_key_value_heads,
            dec.head_dim,
        )
        cache_dtype = enc_out["cross_k"].dtype
        cache_k = np.zeros(cache_shape, dtype=cache_dtype)
        cache_v = np.zeros(cache_shape, dtype=cache_dtype)

        prefill_out = _run_trt_plan(
            dec_plan,
            {
                "input_ids": prompt,
                "position_ids": np.arange(6, dtype=np.int32).reshape(1, 6),
                "cross_k": enc_out["cross_k"],
                "cross_v": enc_out["cross_v"],
                "enc_length": enc_out["enc_length"],
                "cache_k": cache_k,
                "cache_v": cache_v,
                "past_length": np.array([0], dtype=np.int32),
            },
        )
        assert prefill_out["logits"].shape == (1, dec.vocab_size)
        assert prefill_out["new_k"].shape == expected_prefill_kv_shape
        assert prefill_out["new_v"].shape == expected_prefill_kv_shape
        np.testing.assert_allclose(prefill_out["logits"], ref_prefill_logits, atol=atol, rtol=1e-3)

        # Perturbing the masked cross-attention K/V row (index 3 >= enc_length=3) must not change logits.
        perturbed_k = enc_out["cross_k"].copy()
        perturbed_v = enc_out["cross_v"].copy()
        perturbed_k[:, :, 3:, :] = np.asarray(100.0, dtype=cache_dtype)
        perturbed_v[:, :, 3:, :] = np.asarray(-100.0, dtype=cache_dtype)
        masked_out = _run_trt_plan(
            dec_plan,
            {
                "input_ids": prompt,
                "position_ids": np.arange(6, dtype=np.int32).reshape(1, 6),
                "cross_k": perturbed_k,
                "cross_v": perturbed_v,
                "enc_length": enc_out["enc_length"],
                "cache_k": cache_k,
                "cache_v": cache_v,
                "past_length": np.array([0], dtype=np.int32),
            },
        )
        np.testing.assert_allclose(masked_out["logits"], prefill_out["logits"], atol=1e-4, rtol=0.0)

        cache_k[:6] = prefill_out["new_k"]
        cache_v[:6] = prefill_out["new_v"]
        decode_out = _run_trt_plan(
            dec_plan,
            {
                "input_ids": next_tok,
                "position_ids": np.array([[6]], dtype=np.int32),
                "cross_k": enc_out["cross_k"],
                "cross_v": enc_out["cross_v"],
                "enc_length": enc_out["enc_length"],
                "cache_k": cache_k,
                "cache_v": cache_v,
                "past_length": np.array([6], dtype=np.int32),
            },
        )
        assert decode_out["logits"].shape == (1, dec.vocab_size)
        assert decode_out["new_k"].shape == expected_decode_kv_shape
        assert decode_out["new_v"].shape == expected_decode_kv_shape
        np.testing.assert_allclose(decode_out["logits"], ref_decode_logits, atol=atol, rtol=1e-3)

        # Verify exact output shapes and dtypes at joint maximum profile bounds (max_mel_frames
        # encoder input + full 6-token decoder prefill with max_enc_frames cross K/V).
        max_mel = np.zeros(
            (1, spec.frontend.max_mel_frames, spec.encoder.num_mel_bins), dtype=np.float32
        )
        max_enc_out = _run_trt_plan(
            enc_plan,
            {
                "input_features": max_mel,
                "mel_length": np.array([spec.frontend.max_mel_frames - 1], dtype=np.int32),
            },
        )
        expected_max_cross_shape = (
            dec.num_hidden_layers,
            dec.num_attention_heads,
            spec.max_enc_frames,
            dec.head_dim,
        )
        import ml_dtypes

        expected_cache_dtype = np.float32 if compute_dt == FP32 else ml_dtypes.bfloat16
        assert max_enc_out["cross_k"].shape == expected_max_cross_shape
        assert max_enc_out["cross_v"].shape == expected_max_cross_shape
        assert max_enc_out["cross_k"].dtype == expected_cache_dtype
        assert max_enc_out["cross_v"].dtype == expected_cache_dtype
        assert max_enc_out["enc_length"].shape == (1,)
        assert max_enc_out["enc_length"].dtype == np.int32
        max_dec_out = _run_trt_plan(
            dec_plan,
            {
                "input_ids": prompt,
                "position_ids": np.arange(6, dtype=np.int32).reshape(1, 6),
                "cross_k": max_enc_out["cross_k"],
                "cross_v": max_enc_out["cross_v"],
                "enc_length": max_enc_out["enc_length"],
                "cache_k": cache_k,
                "cache_v": cache_v,
                "past_length": np.array([0], dtype=np.int32),
            },
        )
        expected_max_kv_shape = (
            6,
            dec.num_hidden_layers,
            dec.num_key_value_heads,
            dec.head_dim,
        )
        assert max_dec_out["logits"].shape == (1, dec.vocab_size)
        assert max_dec_out["logits"].dtype == np.float32
        assert max_dec_out["new_k"].shape == expected_max_kv_shape
        assert max_dec_out["new_v"].shape == expected_max_kv_shape
        assert max_dec_out["new_k"].dtype == expected_cache_dtype
        assert max_dec_out["new_v"].dtype == expected_cache_dtype


@pytest.mark.trt
@covers_variant(precision="bf16")
def test_bf16_lm_head_preserves_sub_bf16_logit_separation(tmp_path: Path) -> None:
    import ml_dtypes

    from families.cohere_asr_v2.decoder_builder import build_decoder_engine
    from families.cohere_asr_v2.tests.test_config_weights import write_tiny_checkpoint
    from families.cohere_asr_v2.trt_ops import BF16
    from families.cohere_asr_v2.weights import load_weights

    spec, _ = write_tiny_checkpoint(tmp_path)
    weights = load_weights(tmp_path, spec)
    dec = spec.decoder
    dp = "transf_decoder._decoder"

    # Zero residual blocks so final_norm sees embed_tokens[prompt[-1]] directly, then craft two
    # vocab rows whose FP32 dot products with the normalized unit vector differ by ~0.04 (< 0.5
    # BF16 ULP at 16.0, where BF16 ULP is 0.125). A BF16 LM head would round both scores to 16.0.
    for key, arr in list(weights.items()):
        if key.startswith(f"{dp}.layers."):
            weights[key] = np.zeros_like(arr)
    weights[f"{dp}.final_norm.weight"] = np.ones((dec.hidden_size,), dtype=ml_dtypes.bfloat16)

    embed = np.zeros((dec.vocab_size, dec.hidden_size), dtype=np.float32)
    embed[14, :] = 1.0  # normalized final_norm output is all 1.0s
    embed[100, 0] = 16.0
    embed[101, 0] = 16.0
    embed[101, 1] = 0.0390625  # exact BF16 value (5/128), well below 16.0's 0.125 BF16 ULP
    weights[f"{dp}.embedding.token_embedding.weight"] = embed.astype(ml_dtypes.bfloat16)

    dec_plan = build_decoder_engine(spec, weights, compute=BF16, optimization_level=1)
    cache_shape = (
        spec.max_target_positions,
        dec.num_hidden_layers,
        dec.num_key_value_heads,
        dec.head_dim,
    )
    cross_shape = (dec.num_hidden_layers, dec.num_attention_heads, 1, dec.head_dim)
    out = _run_trt_plan(
        dec_plan,
        {
            "input_ids": np.array([[290, 7, 4, 5, 9, 14]], dtype=np.int32),
            "position_ids": np.arange(6, dtype=np.int32).reshape(1, 6),
            "cross_k": np.zeros(cross_shape, dtype=ml_dtypes.bfloat16),
            "cross_v": np.zeros(cross_shape, dtype=ml_dtypes.bfloat16),
            "enc_length": np.array([1], dtype=np.int32),
            "cache_k": np.zeros(cache_shape, dtype=ml_dtypes.bfloat16),
            "cache_v": np.zeros(cache_shape, dtype=ml_dtypes.bfloat16),
            "past_length": np.array([0], dtype=np.int32),
        },
    )
    logits = out["logits"][0]
    assert logits[101] > logits[100] + 0.02
    assert int(np.argmax(logits)) == 101
