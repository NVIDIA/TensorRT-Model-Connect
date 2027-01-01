# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT unit tests for Reformer graph parity, chunking, and negative controls."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from families.reformer.config import load_config
from families.reformer.tests.synthetic import default_raw_config, write_synthetic_checkpoint
from families.reformer.weights import load_weights
from tools.variant_coverage import covers_variant


@pytest.fixture
def _fp32_cuda_torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("Reformer engine tests require CUDA")
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield torch
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def _run_trt_steps(plan: bytes, config, prompt_ids: list[int], decode_ids: list[int], torch):
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    prefill_ctx = engine.create_execution_context()
    decode_ctx = engine.create_execution_context()
    assert prefill_ctx is not None and decode_ctx is not None
    stream = torch.cuda.Stream()
    assert prefill_ctx.set_optimization_profile_async(0, stream.cuda_stream)
    assert decode_ctx.set_optimization_profile_async(1, stream.cuda_stream)
    stream.synchronize()

    cap = engine.get_tensor_shape("cache_k_0")[2]
    caches = {}
    for layer in range(config.num_hidden_layers):
        # Fill unused rows with NaN so any unmasked read from stale rows immediately fails.
        k = torch.full(
            (1, config.num_attention_heads, cap, config.attention_head_size),
            float("nan"),
            dtype=torch.float32,
            device="cuda",
        )
        v = torch.full_like(k, float("nan"))
        caches[f"cache_k_{layer}"] = k
        caches[f"cache_v_{layer}"] = v

    def launch(ctx, tokens: list[int], write_idx: int) -> np.ndarray:
        sq = len(tokens)
        valid = write_idx + sq
        active = min(cap, ((valid + 31) // 32) * 32)
        t_tok = torch.tensor(tokens, dtype=torch.int32, device="cuda")
        t_pos = torch.arange(write_idx, write_idx + sq, dtype=torch.int32, device="cuda")
        t_wr = torch.tensor([write_idx], dtype=torch.int32, device="cuda")
        t_len = torch.tensor([valid], dtype=torch.int32, device="cuda")
        t_kp = torch.arange(active, dtype=torch.int32, device="cuda")
        t_logits = torch.empty((1, config.vocab_size), dtype=torch.float32, device="cuda")

        assert ctx.set_input_shape("token_id", (sq,))
        assert ctx.set_input_shape("position_id", (sq,))
        assert ctx.set_input_shape("key_positions", (active,))
        ctx.set_tensor_address("token_id", t_tok.data_ptr())
        ctx.set_tensor_address("position_id", t_pos.data_ptr())
        ctx.set_tensor_address("cache_write_indices", t_wr.data_ptr())
        ctx.set_tensor_address("key_value_lengths", t_len.data_ptr())
        ctx.set_tensor_address("key_positions", t_kp.data_ptr())
        ctx.set_tensor_address("logits", t_logits.data_ptr())
        for layer in range(config.num_hidden_layers):
            k_ptr = caches[f"cache_k_{layer}"].data_ptr()
            v_ptr = caches[f"cache_v_{layer}"].data_ptr()
            ctx.set_tensor_address(f"cache_k_{layer}", k_ptr)
            ctx.set_tensor_address(f"cache_v_{layer}", v_ptr)
            ctx.set_tensor_address(f"present_k_{layer}", k_ptr)
            ctx.set_tensor_address(f"present_v_{layer}", v_ptr)
        stream.wait_stream(torch.cuda.current_stream())
        assert ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return t_logits.cpu().numpy()[0]

    outputs = [launch(prefill_ctx, prompt_ids, 0)]
    pos = len(prompt_ids)
    for tok in decode_ids:
        outputs.append(launch(decode_ctx, [tok], pos))
        pos += 1
    return outputs


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
@pytest.mark.parametrize("axial", [True, False])
def test_synthetic_trt_matches_transformers_across_local_chunks_and_lsh(
    tmp_path: Path, axial: bool, _fp32_cuda_torch
):
    from transformers import ReformerModelWithLMHead

    from families.reformer.graph import build_engine

    torch = _fp32_cuda_torch
    write_synthetic_checkpoint(tmp_path, raw_config=default_raw_config(axial=axial), seed=11)
    cfg = load_config(tmp_path)
    weights = load_weights(tmp_path, cfg)
    plan = build_engine(cfg, weights, max_cache_length=16, verbose=False)

    ref_model = ReformerModelWithLMHead.from_pretrained(tmp_path, local_files_only=True).to("cuda").eval()
    # Prefill 10 tokens (crossing local chunks 0, 1, 2 where chunk 2 masks chunk 0) then decode 6.
    prompt = [67, 68, 69, 70, 71, 72, 73, 74, 75, 76]
    decode = [77, 78, 79, 80, 81, 82]
    trt_logits = _run_trt_steps(plan, cfg, prompt, decode, torch)

    seq = list(prompt)
    for step, trt_row in enumerate(trt_logits):
        inp = torch.tensor([seq], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            ref_row = ref_model(inp, use_cache=False).logits[0, -1].cpu().numpy()
        assert np.isfinite(trt_row).all()
        max_diff = float(np.max(np.abs(trt_row - ref_row)))
        assert max_diff < 1e-4, f"axial={axial} step={step} len={len(seq)} max_diff={max_diff}"
        if step < len(decode):
            seq.append(decode[step])


@pytest.mark.gpu
@pytest.mark.trt
def test_negative_controls_detect_broken_local_window_and_missing_self_mask(
    tmp_path: Path, monkeypatch, _fp32_cuda_torch
):
    from transformers import ReformerModelWithLMHead

    import families.reformer.graph as reformer_graph

    torch = _fp32_cuda_torch
    # local_attn_chunk_length=4, local_num_chunks_before=1 -> token 12 attends to [8..12].
    write_synthetic_checkpoint(tmp_path, raw_config=default_raw_config(axial=True), seed=19)
    # Give legacy lm_head.decoder.bias a non-zero value to confirm parity with transformers==5.2.0.
    state = torch.load(tmp_path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state["lm_head.decoder.bias"] = torch.full_like(state["lm_head.decoder.bias"], 2.5)
    torch.save(state, tmp_path / "pytorch_model.bin")

    cfg = load_config(tmp_path)
    weights = load_weights(tmp_path, cfg)
    ref_model = (
        ReformerModelWithLMHead.from_pretrained(tmp_path, local_files_only=True).to("cuda").eval()
    )

    prefill = list(range(67, 67 + 12))
    decode = [79, 80]
    ref_rows = []
    seq = list(prefill)
    for step in range(len(decode) + 1):
        with torch.inference_mode():
            ref_rows.append(
                ref_model(torch.tensor([seq], dtype=torch.long, device="cuda"), use_cache=False)
                .logits[0, -1]
                .cpu()
                .numpy()
            )
        if step < len(decode):
            seq.append(decode[step])

    # Healthy engine matches closely on both prefill and decode across chunk boundaries.
    healthy_plan = reformer_graph.build_engine(cfg, weights, max_cache_length=16, verbose=False)
    healthy_rows = _run_trt_steps(healthy_plan, cfg, prefill, decode, torch)
    for row, ref_row in zip(healthy_rows, ref_rows):
        assert float(np.max(np.abs(row - ref_row))) < 1e-4

    # Negative controls: local_num_chunks_before +/- 1 (0 and 2) must fail on prefill and decode.
    for wrong_before in (0, 2):
        bad_cfg = dataclasses.replace(cfg, local_num_chunks_before=wrong_before)
        bad_plan = reformer_graph.build_engine(bad_cfg, weights, max_cache_length=16, verbose=False)
        bad_rows = _run_trt_steps(bad_plan, bad_cfg, prefill, decode, torch)
        for row, ref_row in zip(bad_rows, ref_rows):
            assert float(np.max(np.abs(row - ref_row))) > 1e-2

    # Negative control: dropping the LSH diagonal self-mask (-1e5) must fail on prefill and decode.
    orig_attend = reformer_graph._attend

    def _attend_no_self_mask(net, kind, query, keys, values, masks):
        if kind == "lsh":
            no_self = dict(masks)
            no_self["lsh_not_self"] = masks["lsh_causal_mask"]
            return orig_attend(net, kind, query, keys, values, no_self)
        return orig_attend(net, kind, query, keys, values, masks)

    monkeypatch.setattr(reformer_graph, "_attend", _attend_no_self_mask)
    no_self_plan = reformer_graph.build_engine(cfg, weights, max_cache_length=16, verbose=False)
    no_self_rows = _run_trt_steps(no_self_plan, cfg, prefill, decode, torch)
    for row, ref_row in zip(no_self_rows, ref_rows):
        assert float(np.max(np.abs(row - ref_row))) > 1e-2


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_engine_tracks_transformers_and_keeps_lsh_query_key_fp32(
    tmp_path: Path, monkeypatch, _fp32_cuda_torch
):
    from transformers import ReformerModelWithLMHead

    import families.reformer.graph as reformer_graph

    torch = _fp32_cuda_torch
    write_synthetic_checkpoint(tmp_path, raw_config=default_raw_config(axial=True), seed=23)
    cfg = load_config(tmp_path)
    weights = load_weights(tmp_path, cfg)
    ref_model = (
        ReformerModelWithLMHead.from_pretrained(tmp_path, local_files_only=True).to("cuda").eval()
    )
    prompt = [67, 68, 69, 70, 71, 72, 73, 74, 75, 76]
    decode = [77, 78, 79, 80, 81, 82]
    ref_rows, seq = [], list(prompt)
    for step in range(len(decode) + 1):
        with torch.inference_mode():
            ref_rows.append(
                ref_model(torch.tensor([seq], dtype=torch.long, device="cuda"), use_cache=False)
                .logits[0, -1]
                .cpu()
                .numpy()
            )
        if step < len(decode):
            seq.append(decode[step])

    fp32_gemms = {}
    linear = reformer_graph._Network.linear

    def record(self, tensor, weight, bias=None, *, fp32=False):
        fp32_gemms[id(weight)] = fp32
        return linear(self, tensor, weight, bias, fp32=fp32)

    monkeypatch.setattr(reformer_graph._Network, "linear", record)
    plan = reformer_graph.build_engine(
        cfg, weights, max_cache_length=16, verbose=False, precision="fp16"
    )
    query_keys = {id(layer.query_key_weight) for layer in weights.layers if layer.kind == "lsh"}
    assert query_keys and all(fp32_gemms[key] for key in query_keys)
    assert not any(flag for key, flag in fp32_gemms.items() if key not in query_keys)

    scale = max(float(np.max(np.abs(row))) for row in ref_rows)
    rows = _run_trt_steps(plan, cfg, prompt, decode, torch)
    for step, (row, ref_row) in enumerate(zip(rows, ref_rows)):
        assert np.isfinite(row).all()
        max_diff = float(np.max(np.abs(row - ref_row)))
        # fp16 GEMMs: not bit-equal to the float32 reference, but within fp16 rounding.
        assert 0.0 < max_diff < 1e-2 * scale, f"step={step} max_diff={max_diff} scale={scale}"


def test_build_engine_rejects_unknown_precision(tmp_path: Path):
    pytest.importorskip("tensorrt")
    from families.reformer.graph import build_engine

    write_synthetic_checkpoint(tmp_path)
    cfg = load_config(tmp_path)
    with pytest.raises(ValueError, match="precision must be one of"):
        build_engine(
            cfg, load_weights(tmp_path, cfg), max_cache_length=16, verbose=False, precision="bf16"
        )
