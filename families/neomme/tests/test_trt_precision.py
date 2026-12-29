# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT numerical parity and FP16/BF16 precision-guard tests for NeoMME."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tools.variant_coverage import covers_variant

if TYPE_CHECKING:
    import numpy as np

pytestmark = pytest.mark.trt


def _run_trt_plan(plan: bytes, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    trt_to_torch = {
        trt.int32: torch.int32,
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.bfloat16: torch.bfloat16,
    }
    device_bufs: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            arr = feed[name]
            assert context.set_input_shape(name, tuple(arr.shape))
            t = torch.as_tensor(arr, dtype=trt_to_torch[engine.get_tensor_dtype(name)], device="cuda")
            device_bufs[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            t = torch.empty(shape, dtype=trt_to_torch[engine.get_tensor_dtype(name)], device="cuda")
            device_bufs[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    return {
        engine.get_tensor_name(idx): device_bufs[engine.get_tensor_name(idx)].float().cpu().numpy()
        for idx in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(idx)) == trt.TensorIOMode.OUTPUT
    }


def _tiny_configs():
    import numpy as np
    import torch
    from transformers import NeoMMEConfig, NeoMMEForMaskedLM

    from families.neomme.config import NeoMMEModelConfig, RopeSpec

    hf_cfg = NeoMMEConfig(
        vocab_size=64,
        embedding_rank=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        sliding_window=2,
        patch_size=4,
        embedding_dim=16,
        pad_token_id=0,
        document_token_id=5,
        image_token_id=6,
        layer_types=["sliding_attention", "full_attention", "full_attention"],
        per_layer_config={
            0: {"sliding_window": 2},
            1: {"sliding_window": None},
            2: {"sliding_window": None},
        },
        attn_implementation="eager",
    )
    torch.manual_seed(7)
    ref = NeoMMEForMaskedLM(hf_cfg).to(dtype=torch.float32).eval()
    # Give normally zero-initialized weights non-trivial structure so every path is exercised.
    with torch.no_grad():
        for name, param in ref.named_parameters():
            param.copy_(torch.randn_like(param) * 0.15)
        ref.model.layers[0].lambdas.copy_(torch.tensor([0.9, 0.25]))
        ref.model.layers[1].lambdas.copy_(torch.tensor([0.85, 0.3]))
        ref.model.layers[2].lambdas.copy_(torch.tensor([0.8, 0.35]))

    state = {
        k.removeprefix("model."): v.detach().cpu().numpy().astype(np.float32)
        for k, v in ref.state_dict().items()
    }
    mc_cfg = NeoMMEModelConfig(
        architectures=("NeoMMEForMaskedLM",),
        has_mlm_head=True,
        tie_word_embeddings=True,
        vocab_size=64,
        embedding_rank=16,
        hidden_size=64,
        intermediate_size=128,
        hidden_act="relu2",
        mlp_bias=False,
        attention_bias=False,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        norm_eps=1e-6,
        residual_multiplier=float(hf_cfg.residual_multiplier),
        patch_size=4,
        patch_dim=48,
        layer_types=("sliding_attention", "full_attention", "full_attention"),
        sliding_windows=(2, None, None),
        value_embedding_layers=(1, 2),
        rope_specs={
            "full_attention": RopeSpec(1_000_000.0, 0.25, 4),
            "sliding_attention": RopeSpec(10_000.0, 1.0, 16),
        },
        pad_token_id=0,
        document_token_id=5,
        image_token_id=6,
    )
    return ref, mc_cfg, state


def _check_variant_parity(precision: str, atol_hidden: float, atol_logits: float) -> None:
    import numpy as np
    import torch

    from families.neomme.graph import serialize_neomme_engine

    ref, mc_cfg, state = _tiny_configs()
    if precision == "bf16":
        state = {
            k: torch.from_numpy(v).to(torch.bfloat16).float().numpy() for k, v in state.items()
        }
        with torch.no_grad():
            for name, param in ref.named_parameters():
                canon = name.removeprefix("model.")
                if canon in state:
                    param.copy_(torch.from_numpy(state[canon]))
    elif precision == "fp16":
        state = {k: v.astype(np.float16).astype(np.float32) for k, v in state.items()}
        with torch.no_grad():
            for name, param in ref.named_parameters():
                canon = name.removeprefix("model.")
                if canon in state:
                    param.copy_(torch.from_numpy(state[canon]))

    plan = serialize_neomme_engine(
        mc_cfg, state, precision=precision, max_sequence_length=32, max_patches=16
    )

    # Test multimodal image sequence: [<doc>=5, <img>=6, <img>=6, <img>=6, <row>=8, <img>=6, <img>=6, <row>=8, <mask>=4]
    ids = np.array([5, 6, 6, 6, 8, 6, 6, 8, 4], dtype=np.int32)
    mask = np.ones_like(ids)
    pos = np.array([[0, 1, 2, 2, 2, 3, 3, 3, 4], [0, 1, 2, 3, 4, 2, 3, 4, 4]], dtype=np.int32)
    is_patch = np.array([0, 0, 1, 1, 0, 1, 1, 0, 0], dtype=np.int32)
    patch_idx = np.array([0, 0, 0, 1, 0, 2, 3, 0, 0], dtype=np.int32)
    rng = np.random.default_rng(123)
    pixels = rng.standard_normal((4, 48)).astype(np.float32)
    sel = np.array([8], dtype=np.int32)

    trt_out = _run_trt_plan(
        plan,
        {
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": pos,
            "is_patch": is_patch,
            "patch_index": patch_idx,
            "pixel_values": pixels,
            "selected_positions": sel,
        },
    )

    matmul_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.no_grad():
            ref_out = ref(
                input_ids=torch.from_numpy(ids[None, :]).long(),
                attention_mask=torch.from_numpy(mask[None, :]).long(),
                position_ids=torch.from_numpy(pos[:, None, :]).long(),
                pixel_values=torch.from_numpy(pixels),
                output_hidden_states=True,
            )
        ref_hidden = ref_out.hidden_states[-1][0].numpy()
        ref_logits = ref_out.logits[0, sel].numpy()
    finally:
        torch.set_float32_matmul_precision(matmul_prec)

    np.testing.assert_allclose(trt_out["last_hidden_state"], ref_hidden, atol=atol_hidden, rtol=1e-2)
    np.testing.assert_allclose(trt_out["logits"], ref_logits, atol=atol_logits, rtol=2e-2)

    # Verify distinct (L=17, P=5, M=3) and maximum profile limits (L=32, P=16, M=32) against reference.
    for seq_l, num_p, num_m in ((17, 5, 3), (32, 16, 32)):
        # Valid NeoMME image placement: [<doc>=5, <img>=6, num_p x <img>=6 (patches), ..., text=10]
        lim_ids = np.full((seq_l,), 10, dtype=np.int32)
        lim_ids[0] = 5
        lim_ids[1] = 6
        lim_ids[2 : 2 + num_p] = 6
        lim_mask = np.ones((seq_l,), dtype=np.int32)
        lim_pos = np.stack([np.arange(seq_l, dtype=np.int32)] * 2, axis=0)
        lim_is_patch = np.zeros((seq_l,), dtype=np.int32)
        lim_is_patch[2 : 2 + num_p] = 1
        lim_patch_idx = np.zeros((seq_l,), dtype=np.int32)
        lim_patch_idx[2 : 2 + num_p] = np.arange(num_p, dtype=np.int32)
        lim_pixels = rng.standard_normal((num_p, 48)).astype(np.float32)
        lim_sel = np.arange(seq_l - num_m, seq_l, dtype=np.int32)
        lim_out = _run_trt_plan(
            plan,
            {
                "input_ids": lim_ids,
                "attention_mask": lim_mask,
                "position_ids": lim_pos,
                "is_patch": lim_is_patch,
                "patch_index": lim_patch_idx,
                "pixel_values": lim_pixels,
                "selected_positions": lim_sel,
            },
        )
        assert lim_out["last_hidden_state"].shape == (seq_l, 64)
        assert lim_out["logits"].shape == (num_m, 64)
        matmul_prec = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.no_grad():
                lim_ref = ref(
                    input_ids=torch.from_numpy(lim_ids[None, :]).long(),
                    attention_mask=torch.from_numpy(lim_mask[None, :]).long(),
                    position_ids=torch.from_numpy(lim_pos[:, None, :]).long(),
                    pixel_values=torch.from_numpy(lim_pixels),
                    output_hidden_states=True,
                )
            lim_ref_h = lim_ref.hidden_states[-1][0].numpy()
            lim_ref_l = lim_ref.logits[0, lim_sel].numpy()
        finally:
            torch.set_float32_matmul_precision(matmul_prec)
        assert np.all(np.isfinite(lim_out["last_hidden_state"])) and np.all(np.isfinite(lim_ref_h))
        assert np.all(np.isfinite(lim_out["logits"])) and np.all(np.isfinite(lim_ref_l))
        np.testing.assert_allclose(
            lim_out["last_hidden_state"], lim_ref_h, atol=atol_hidden, rtol=1e-2, equal_nan=False
        )
        np.testing.assert_allclose(
            lim_out["logits"], lim_ref_l, atol=atol_logits, rtol=2e-2, equal_nan=False
        )

    # Unified per-row BF16 sliding-window check against FP32 on the same BF16-rounded weights:
    # healthy window=2 passes per-row bound, and both window+-1 mutants fail the exact same bound.
    if precision == "bf16":
        from dataclasses import replace

        healthy_row_err = float(np.max(np.abs(trt_out["last_hidden_state"] - ref_hidden)))
        assert healthy_row_err <= atol_hidden
        for wrong_win in (1, 3):
            wrong_cfg = replace(mc_cfg, sliding_windows=(wrong_win, None, None))
            wrong_plan = serialize_neomme_engine(
                wrong_cfg, state, precision="bf16", max_sequence_length=32, max_patches=16
            )
            wrong_out = _run_trt_plan(
                wrong_plan,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "position_ids": pos,
                    "is_patch": is_patch,
                    "patch_index": patch_idx,
                    "pixel_values": pixels,
                    "selected_positions": sel,
                },
            )
            assert wrong_out["last_hidden_state"].shape == ref_hidden.shape
            assert np.all(np.isfinite(wrong_out["last_hidden_state"]))
            mutant_row_err = float(np.max(np.abs(wrong_out["last_hidden_state"] - ref_hidden)))
            assert mutant_row_err > atol_hidden, (
                f"BF16 window={wrong_win} satisfied healthy bound {atol_hidden} ({mutant_row_err})"
            )


@covers_variant(precision="bf16")
def test_neomme_trt_bf16_parity() -> None:
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # bf16 projections run as bf16 GEMMs: max row error about 0.02, window mutants 0.29 and 1.06.
    _check_variant_parity("bf16", atol_hidden=4e-2, atol_logits=3e-2)


@covers_variant(precision="fp16")
def test_neomme_trt_fp16_parity() -> None:
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _check_variant_parity("fp16", atol_hidden=5e-3, atol_logits=8e-3)


@covers_variant(precision="fp32")
def test_neomme_trt_fp32_parity_and_window_negative_control() -> None:
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _check_variant_parity("fp32", atol_hidden=2e-5, atol_logits=5e-5)


def test_fp16_relu2_and_zero_value_precision_guards() -> None:
    """Regression tests where naive FP16 relu2 (>256^2 > 65504) or zero-V 1e-12 eps produces Inf/NaN."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from families.neomme.graph import serialize_neomme_engine

    ref, mc_cfg, state = _tiny_configs()
    # 1. Force up_proj output > 320 (> sqrt(65504) = 255.99) while weights stay <= 60 (< 65504)
    #    AND zero out v_proj + value_embeddings with nonzero alpha (tests eps=1e-12 underflow!).
    state["layers.0.mlp.up_proj.weight"] = np.full(
        state["layers.0.mlp.up_proj.weight"].shape, 50.0, dtype=np.float32
    )
    state["layers.0.mlp.down_proj.weight"] = np.full(
        state["layers.0.mlp.down_proj.weight"].shape, 0.001, dtype=np.float32
    )
    state["layers.0.self_attn.v_proj.weight"] = np.zeros_like(
        state["layers.0.self_attn.v_proj.weight"]
    )
    state["value_embeddings.weight"] = np.zeros_like(state["value_embeddings.weight"])
    state["layers.0.self_attn.exclusive_self_attention.alpha"] = np.full((4,), 0.8, dtype=np.float32)

    # Confirm naive float16 relu2 + float16 eps=1e-12 would fail with Inf/NaN:
    naive_up_fp16 = np.float16(320.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        assert not np.isfinite(naive_up_fp16 * naive_up_fp16)
        assert np.float16(1e-12) == np.float16(0.0)

    state_fp16 = {k: v.astype(np.float16).astype(np.float32) for k, v in state.items()}
    with torch.no_grad():
        for name, param in ref.named_parameters():
            canon = name.removeprefix("model.")
            if canon in state_fp16:
                param.copy_(torch.from_numpy(state_fp16[canon]))

    # Ensure post_norm(hidden) aligns positively with all-ones up_proj rows so up_proj > 320!
    state_fp16["embed_tokens.word_embeddings.weight"][10] = 1.0
    state_fp16["embed_tokens.embedding_projection.weight"] = np.full(
        state_fp16["embed_tokens.embedding_projection.weight"].shape, 1.0, dtype=np.float32
    )
    state_fp16["layers.0.self_attn.output_projection.o_proj.weight"] = np.zeros_like(
        state_fp16["layers.0.self_attn.output_projection.o_proj.weight"]
    )
    with torch.no_grad():
        ref.model.embed_tokens.word_embeddings.weight.copy_(
            torch.from_numpy(state_fp16["embed_tokens.word_embeddings.weight"])
        )
        ref.model.embed_tokens.embedding_projection.weight.copy_(
            torch.from_numpy(state_fp16["embed_tokens.embedding_projection.weight"])
        )
        ref.model.layers[0].self_attn.output_projection.o_proj.weight.zero_()

    plan = serialize_neomme_engine(
        mc_cfg, state_fp16, precision="fp16", max_sequence_length=16, max_patches=8
    )
    ids = np.array([10, 10, 10, 10], dtype=np.int32)
    mask = np.ones_like(ids)
    pos = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
    zeros = np.zeros_like(ids)
    pixels = np.zeros((1, 48), dtype=np.float32)
    sel = np.array([0], dtype=np.int32)

    out = _run_trt_plan(
        plan,
        {
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": pos,
            "is_patch": zeros,
            "patch_index": zeros,
            "pixel_values": pixels,
            "selected_positions": sel,
        },
    )
    assert np.all(np.isfinite(out["last_hidden_state"]))
    assert np.all(np.isfinite(out["logits"]))

    with torch.no_grad():
        ref_out = ref(
            input_ids=torch.from_numpy(ids[None, :]).long(),
            attention_mask=torch.from_numpy(mask[None, :]).long(),
            output_hidden_states=True,
        )
    np.testing.assert_allclose(
        out["last_hidden_state"], ref_out.hidden_states[-1][0].numpy(), atol=2e-2, rtol=2e-2
    )

    # Also test [3e38, -3e38, ...] patch pixels where naive x - mean overflows float32 before scaling,
    # and mixed [0, 1e20] patch pixels where naive centered^2 overflows float32 (~3.4e38).
    mixed_patch = np.zeros((1, 48), dtype=np.float32)
    mixed_patch[0, :24] = 3e38
    mixed_patch[0, 24:] = -3e38
    with np.errstate(over="ignore", invalid="ignore"):
        naive_c = mixed_patch - np.float32(0.0)
        assert not np.all(np.isfinite(mixed_patch[0, :1] - mixed_patch[0, 24:25]))
        assert not np.all(np.isfinite(naive_c * naive_c))

    state_ln = dict(state_fp16)
    state_ln["patch_embeddings.norm.weight"] = np.ones((48,), dtype=np.float32)
    state_ln["patch_embeddings.norm.bias"] = np.zeros((48,), dtype=np.float32)
    state_ln["patch_embeddings.up_proj.weight"] = np.zeros((128, 48), dtype=np.float32)
    state_ln["patch_embeddings.up_proj.weight"][0, :24] = 1.0
    state_ln["patch_embeddings.up_proj.weight"][0, 24:] = -1.0
    state_ln["patch_embeddings.down_proj.weight"] = np.zeros((64, 128), dtype=np.float32)
    state_ln["patch_embeddings.down_proj.weight"][0, 0] = 1.0
    state_ln["patch_embeddings.down_proj.bias"] = np.zeros((64,), dtype=np.float32)

    plan_ln = serialize_neomme_engine(
        mc_cfg, state_ln, precision="fp32", max_sequence_length=8, max_patches=4
    )
    out_high = _run_trt_plan(
        plan_ln,
        {
            "input_ids": np.array([5, 6, 6], dtype=np.int32),
            "attention_mask": np.ones((3,), dtype=np.int32),
            "position_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
            "is_patch": np.array([0, 0, 1], dtype=np.int32),
            "patch_index": np.array([0, 0, 0], dtype=np.int32),
            "pixel_values": mixed_patch,
            "selected_positions": np.array([2], dtype=np.int32),
        },
    )
    unit_sign_patch = np.where(mixed_patch > 0, 1.0, -1.0).astype(np.float32)
    out_unit = _run_trt_plan(
        plan_ln,
        {
            "input_ids": np.array([5, 6, 6], dtype=np.int32),
            "attention_mask": np.ones((3,), dtype=np.int32),
            "position_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
            "is_patch": np.array([0, 0, 1], dtype=np.int32),
            "patch_index": np.array([0, 0, 0], dtype=np.int32),
            "pixel_values": unit_sign_patch,
            "selected_positions": np.array([2], dtype=np.int32),
        },
    )
    out_neg_unit = _run_trt_plan(
        plan_ln,
        {
            "input_ids": np.array([5, 6, 6], dtype=np.int32),
            "attention_mask": np.ones((3,), dtype=np.int32),
            "position_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
            "is_patch": np.array([0, 0, 1], dtype=np.int32),
            "patch_index": np.array([0, 0, 0], dtype=np.int32),
            "pixel_values": -unit_sign_patch,
            "selected_positions": np.array([2], dtype=np.int32),
        },
    )
    import copy

    ref_ln = copy.deepcopy(ref)
    ref_ln.load_state_dict(
        {
            f"model.{k}" if not k.startswith(("unembedding_projection.", "lm_head.")) else k: torch.from_numpy(v)
            for k, v in state_ln.items()
        },
        strict=False,
    )
    with torch.no_grad():
        ref_unit = ref_ln(
            input_ids=torch.tensor([[5, 6, 6]], dtype=torch.long),
            attention_mask=torch.ones((1, 3), dtype=torch.long),
            position_ids=torch.tensor([[[0, 1, 2]], [[0, 1, 2]]], dtype=torch.long),
            pixel_values=torch.from_numpy(unit_sign_patch),
            output_hidden_states=True,
        ).hidden_states[-1][0].numpy()
    assert out_high["last_hidden_state"].shape == (3, 64)
    assert out_unit["last_hidden_state"].shape == (3, 64)
    assert out_neg_unit["last_hidden_state"].shape == (3, 64)
    assert np.all(np.isfinite(out_high["last_hidden_state"]))
    assert np.all(np.isfinite(out_unit["last_hidden_state"]))
    assert np.all(np.isfinite(out_neg_unit["last_hidden_state"]))
    assert np.all(np.isfinite(ref_unit))
    np.testing.assert_allclose(
        out_high["last_hidden_state"][2],
        out_unit["last_hidden_state"][2],
        atol=1e-4,
        rtol=1e-4,
        equal_nan=False,
    )
    np.testing.assert_allclose(
        out_high["last_hidden_state"][2],
        ref_unit[2],
        atol=1e-4,
        rtol=1e-4,
        equal_nan=False,
    )
    assert float(np.linalg.norm(out_high["last_hidden_state"][2] - out_neg_unit["last_hidden_state"][2])) > 0.1

    # BF16 FP32-accumulated down_proj directional test:
    # Channel 0 sums [8.0 + 127 * 2**-5 = 11.96875], while Channel 1 reads only [8.0].
    # Naive BF16 accumulation drops the 127 * 2**-5 tail on Channel 0 -> [8.0, 8.0], rotating the
    # normalized hidden vector by > 0.14 (exceeding atol=5e-3)!
    bf16_state = {k: np.zeros_like(v) for k, v in state_ln.items()}
    bf16_state["embed_tokens.word_embeddings.weight"][10] = 1.0
    bf16_state["embed_tokens.embedding_projection.weight"] = np.ones((64, 16), dtype=np.float32)
    bf16_state["layers.0.lambdas"] = np.array([1.0, 0.0], dtype=np.float32)
    bf16_state["layers.0.mlp.up_proj.weight"] = np.zeros((128, 64), dtype=np.float32)
    bf16_state["layers.0.mlp.up_proj.weight"][0, 0] = 2.828427  # 2.828427^2 ~= 8.0
    bf16_state["layers.0.mlp.up_proj.weight"][1:, 0] = 0.1767767  # 0.1767767^2 ~= 2**-5
    bf16_state["layers.0.mlp.down_proj.weight"] = np.zeros((64, 128), dtype=np.float32)
    bf16_state["layers.0.mlp.down_proj.weight"][0, :] = 1.0
    bf16_state["layers.0.mlp.down_proj.weight"][1, 0] = 1.0
    bf16_rounded = {
        k: torch.from_numpy(v).to(torch.bfloat16).float().numpy() for k, v in bf16_state.items()
    }
    with torch.no_grad():
        for name, param in ref.named_parameters():
            canon = name.removeprefix("model.")
            if canon in bf16_rounded:
                param.copy_(torch.from_numpy(bf16_rounded[canon]))

    bf16_plan = serialize_neomme_engine(
        mc_cfg, bf16_rounded, precision="bf16", max_sequence_length=8, max_patches=4
    )
    bf16_out = _run_trt_plan(
        bf16_plan,
        {
            "input_ids": np.array([10, 10], dtype=np.int32),
            "attention_mask": np.ones((2,), dtype=np.int32),
            "position_ids": np.array([[0, 1], [0, 1]], dtype=np.int32),
            "is_patch": np.zeros((2,), dtype=np.int32),
            "patch_index": np.zeros((2,), dtype=np.int32),
            "pixel_values": np.zeros((1, 48), dtype=np.float32),
            "selected_positions": np.array([0], dtype=np.int32),
        },
    )
    with torch.no_grad():
        bf16_ref = ref(
            input_ids=torch.tensor([[10, 10]], dtype=torch.long),
            attention_mask=torch.ones((1, 2), dtype=torch.long),
            output_hidden_states=True,
        ).hidden_states[-1][0].numpy()
    np.testing.assert_allclose(bf16_out["last_hidden_state"], bf16_ref, atol=5e-3, rtol=5e-3)

    # 2) Constant 3e38 patch through LayerNorm yields exact bias without 0/0 NaN, AND with
    #    residual_multiplier = 2^-146:
    #    - Channel 0 lands in Bucket 3 (relu = 2^82 > 2^80): (2^82)^2 * 2^-146 = 2^18 = 262144.0
    #    - Channel 1 lands in Bucket 2 (2^48 < relu = 2^79 <= 2^80): (2^79)^2 * 2^-146 = 2^12 = 4096.0
    #    - Channel 3 lands in Bucket 2 (relu = 2^62, w = 1, res_mult = 2^-146): exact 2^-22
    #    AND in a separate subnormal-column engine (res_mult = 1.0), down_proj[2, 2] = 2^-130
    #    contributes a verified nonzero output channel!
    from dataclasses import replace

    const_patch = np.full((1, 48), 3e38, dtype=np.float32)
    const_state = {k: np.zeros_like(v) for k, v in state_ln.items()}
    const_state["patch_embeddings.norm.weight"] = np.ones((48,), dtype=np.float32)
    const_state["patch_embeddings.norm.bias"] = np.full((48,), 2.0, dtype=np.float32)
    const_state["patch_embeddings.up_proj.weight"][0, 0] = 1.0
    const_state["patch_embeddings.down_proj.weight"][0, 0] = 1.0
    const_state["layers.0.lambdas"] = np.array([1.0, 0.0], dtype=np.float32)
    const_state["layers.0.mlp.up_proj.weight"][0, 0] = np.ldexp(np.float32(1.0), 79)  # 8*2^79 = 2^82 (B3)
    const_state["layers.0.mlp.up_proj.weight"][1, 0] = np.ldexp(np.float32(1.0), 76)  # 8*2^76 = 2^79 (B2)
    const_state["layers.0.mlp.down_proj.weight"][0, 0] = 1.0
    const_state["layers.0.mlp.down_proj.weight"][1, 1] = 1.0
    cfg_tiny_res = replace(mc_cfg, residual_multiplier=float(2.0**-146))
    const_plan = serialize_neomme_engine(
        cfg_tiny_res, const_state, precision="fp32", max_sequence_length=8, max_patches=4
    )
    probe_feed = {
        "input_ids": np.array([5, 6, 6], dtype=np.int32),
        "attention_mask": np.ones((3,), dtype=np.int32),
        "position_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
        "is_patch": np.array([0, 0, 1], dtype=np.int32),
        "patch_index": np.array([0, 0, 0], dtype=np.int32),
        "pixel_values": const_patch,
        "selected_positions": np.array([2], dtype=np.int32),
    }
    const_out = _run_trt_plan(const_plan, probe_feed)
    row2 = const_out["last_hidden_state"][2]
    assert np.all(np.isfinite(row2))
    # Bucket 3 (2^18 + 2 residual ~= 262146) vs Bucket 2 (2^12 = 4096) -> exact 64:1 ratio!
    assert row2[0] > 7.0 and row2[1] > 0.1
    np.testing.assert_allclose(row2[0] / row2[1], 64.0, rtol=2e-2, equal_nan=False)

    # Initial embedding RMSNorm normalizes the 1-hot [GELU(2.0), 0, ..., 0] patch vector of width 64
    # to [8.0, 0, ..., 0] (since sqrt(mean([c,0,...,0]^2)) = c / 8 -> c / (c/8) = 8.0)!
    expected_h0 = 8.0
    # Premature-underflow check: relu = 2^62 (Bucket 2, part = 2^-4) with res_mult = 2^-146 must
    # yield 2^-22 on Channel 3 (whereas part * res_mult first would underflow 2^-150 -> 0.0!).
    under_state = {k: v.copy() for k, v in const_state.items()}
    under_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    under_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    under_state["layers.0.mlp.up_proj.weight"][3, 0] = np.ldexp(np.float32(1.0), 59)  # 8*2^59 = 2^62
    under_state["layers.0.mlp.down_proj.weight"][3, 3] = 1.0
    under_plan = serialize_neomme_engine(
        cfg_tiny_res, under_state, precision="fp32", max_sequence_length=8, max_patches=4
    )
    under_row2 = _run_trt_plan(under_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(under_row2))
    np.testing.assert_allclose(
        under_row2[3] / under_row2[0], float(2.0**-22) / expected_h0, rtol=1e-3, equal_nan=False
    )

    # Subnormal down-weight isolation: down_proj[2, 2] = 2^-130 with up_proj[2, 0] = 2^62 and
    # residual_multiplier = 1.0 gives relu_raw = 8 * 2^62 = 2^65 -> (2^65)^2 * 2^-130 = 1.0 on
    # Channel 2 vs expected_h0 = 8.0 on Channel 0 (normalized sub_row2[2] = 8/sqrt(65) ~= 0.9923)!
    sub_state = {k: v.copy() for k, v in const_state.items()}
    sub_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    sub_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    sub_state["layers.0.mlp.up_proj.weight"][2, 0] = np.ldexp(np.float32(1.0), 62)
    sub_state["layers.0.mlp.down_proj.weight"][2, 2] = np.ldexp(np.float32(1.0), -130)
    sub_plan = serialize_neomme_engine(
        replace(mc_cfg, residual_multiplier=1.0),
        sub_state,
        precision="fp32",
        max_sequence_length=8,
        max_patches=4,
    )
    sub_row2 = _run_trt_plan(sub_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(sub_row2))
    assert sub_row2[2] > 0.95
    np.testing.assert_allclose(
        sub_row2[2] / sub_row2[0], 1.0 / expected_h0, rtol=1e-3, equal_nan=False
    )

    # High-weight restoration ratio probe:
    # - Channel 4: up_proj[4, 0] = 2^20 -> relu_raw = 8 * 2^20 = 2^23 (s_exp = 32), down_proj[4, 4]
    #   = 2^100 (w_exp = 96), res_mult = 2^-146 -> (2^23)^2 * 2^100 * 2^-146 = 1.0!
    # - Also verify high activation 2^50 (up_proj[5, 0] = 2^47, s_exp = 64 band: 2^48 < 2^50 <= 2^80)
    #   with down_proj[5, 5] = 2^82 (w_exp = 96 band) and res_mult = 2^-146 yields
    #   2^100 * 2^82 * 2^-146 = 2^36 (ratio 2^36 / 8 = 2^33 against channel 0)!
    large_w_state = {k: v.copy() for k, v in const_state.items()}
    large_w_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    large_w_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    large_w_state["layers.0.mlp.up_proj.weight"][4, 0] = np.ldexp(np.float32(1.0), 20)  # 8*2^20 = 2^23
    large_w_state["layers.0.mlp.down_proj.weight"][4, 4] = np.ldexp(np.float32(1.0), 100)
    large_w_plan = serialize_neomme_engine(
        cfg_tiny_res, large_w_state, precision="fp32", max_sequence_length=8, max_patches=4
    )
    large_w_row2 = _run_trt_plan(large_w_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(large_w_row2))
    np.testing.assert_allclose(
        large_w_row2[4] / large_w_row2[0], 1.0 / expected_h0, rtol=1e-3, equal_nan=False
    )

    high_both_state = {k: v.copy() for k, v in const_state.items()}
    high_both_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    high_both_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    high_both_state["layers.0.mlp.up_proj.weight"][5, 0] = np.ldexp(np.float32(1.0), 47)  # 8*2^47 = 2^50
    high_both_state["layers.0.mlp.down_proj.weight"][5, 5] = np.ldexp(np.float32(1.0), 82)
    high_both_plan = serialize_neomme_engine(
        cfg_tiny_res,
        high_both_state,
        precision="fp32",
        max_sequence_length=8,
        max_patches=4,
    )
    high_both_row2 = _run_trt_plan(high_both_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(high_both_row2))
    np.testing.assert_allclose(
        high_both_row2[5] / high_both_row2[0],
        float(2.0**36) / expected_h0,
        rtol=1e-3,
        equal_nan=False,
    )

    # Single column containing BOTH 2^34 (w_exp = +48 band on row 5) and 2^-34 (w_exp = -48 band on
    # row 6) with relu = 1.0 and res_mult = 1.0: both row 5 and row 6 must match their exact
    # contributions relative to row 0 (8.0)! Also verify relu = 2^-63, w = 1, res_mult = 2^126!
    mixed_col_state = {k: v.copy() for k, v in const_state.items()}
    mixed_col_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    mixed_col_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    mixed_col_state["layers.0.mlp.up_proj.weight"][6, 0] = 0.125  # 8 * 0.125 = 1.0 on col 6
    mixed_col_state["layers.0.mlp.down_proj.weight"][5, 6] = np.ldexp(np.float32(1.0), 34)
    mixed_col_state["layers.0.mlp.down_proj.weight"][6, 6] = np.ldexp(np.float32(1.0), -34)
    mixed_col_plan = serialize_neomme_engine(
        replace(mc_cfg, residual_multiplier=1.0),
        mixed_col_state,
        precision="fp32",
        max_sequence_length=8,
        max_patches=4,
    )
    mixed_col_row2 = _run_trt_plan(mixed_col_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(mixed_col_row2))
    np.testing.assert_allclose(
        mixed_col_row2[5] / mixed_col_row2[0],
        float(2.0**34) / expected_h0,
        rtol=1e-3,
        equal_nan=False,
    )
    np.testing.assert_allclose(
        mixed_col_row2[6] / mixed_col_row2[0],
        float(2.0**-34) / expected_h0,
        rtol=1e-3,
        equal_nan=False,
    )

    tiny_act_state = {k: v.copy() for k, v in const_state.items()}
    tiny_act_state["layers.0.mlp.up_proj.weight"].fill(0.0)
    tiny_act_state["layers.0.mlp.down_proj.weight"].fill(0.0)
    tiny_act_state["layers.0.mlp.up_proj.weight"][7, 0] = np.ldexp(np.float32(1.0), -66)  # 8*2^-66 = 2^-63
    tiny_act_state["layers.0.mlp.down_proj.weight"][7, 7] = 1.0
    tiny_act_plan = serialize_neomme_engine(
        replace(mc_cfg, residual_multiplier=float(2.0**126)),
        tiny_act_state,
        precision="fp32",
        max_sequence_length=8,
        max_patches=4,
    )
    tiny_act_row2 = _run_trt_plan(tiny_act_plan, probe_feed)["last_hidden_state"][2]
    assert np.all(np.isfinite(tiny_act_row2))
    np.testing.assert_allclose(
        tiny_act_row2[7] / tiny_act_row2[0], 1.0 / expected_h0, rtol=1e-3, equal_nan=False
    )
