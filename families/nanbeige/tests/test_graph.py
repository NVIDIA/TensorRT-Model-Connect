# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.nanbeige import model


def _request(**overrides):
    defaults = {
        "model_dir": Path("."),
        "output_path": Path("out.bundle"),
        "family": "nanbeige",
        "task": "text_continuation",
        "backend": "trt",
        "precision": "bf16",
        "max_batch_size": 1,
        "max_sequence_length": 64,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "dynamic_kv_cache": False,
        "quantization": None,
        "fp32_layers": (),
        "graph_transform": None,
        "mtp_seq_len": None,
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "verbose": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_build_rejects_dynamic_kv_cache() -> None:
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        model.build(_request(dynamic_kv_cache=True), None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"task": "text_generation"},
        {"backend": "rtx"},
        {"precision": "fp16"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "nvfp4"},
        {"quantization": "int8"},
        {"quantization": "fp8", "precision": "fp16"},
        {"fp32_layers": ("0",)},
        {"graph_transform": "custom"},
        {"mtp_seq_len": 2},
        {"image_height": 224},
    ],
)
def test_build_rejects_unsupported_request_options(overrides: dict) -> None:
    with pytest.raises(ValueError):
        model.build(_request(**overrides), None)


def _torch_looped_reference(cfg, weights_bf16: dict, token_ids, mask_shift: int = 0):
    import torch
    import torch.nn.functional as F

    weights_fp32 = {k: v.float() for k, v in weights_bf16.items()}

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + cfg.epsilon)) * w

    seq_len = token_ids.shape[0]
    positions = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = 1.0 / (
        cfg.theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)
    )
    angles = torch.outer(positions, inv_freq)
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = cfg.head_dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    hidden = weights_fp32["model.embed_tokens.weight"][token_ids]
    norm_w = weights_fp32["model.norm.weight"]
    repeat = cfg.heads // cfg.kv_heads
    scale = cfg.head_dim**-0.5
    q_idx = torch.arange(seq_len)[:, None]
    k_idx = torch.arange(seq_len)[None, :]
    allowed = k_idx <= torch.clamp(q_idx + mask_shift, min=0, max=seq_len - 1)
    causal = torch.where(allowed, 0.0, float("-inf"))

    for loop_idx in range(cfg.num_loops):
        for layer_idx in range(cfg.layers):
            prefix = f"model.layers.{layer_idx}"
            residual = hidden
            h = rms_norm(hidden, weights_fp32[f"{prefix}.input_layernorm.weight"])
            q = (h @ weights_fp32[f"{prefix}.self_attn.q_proj.weight"].T).view(
                seq_len, cfg.heads, cfg.head_dim
            )
            k = (h @ weights_fp32[f"{prefix}.self_attn.k_proj.weight"].T).view(
                seq_len, cfg.kv_heads, cfg.head_dim
            )
            v = (h @ weights_fp32[f"{prefix}.self_attn.v_proj.weight"].T).view(
                seq_len, cfg.kv_heads, cfg.head_dim
            )
            q = apply_rope(q).transpose(0, 1)
            k = apply_rope(k).transpose(0, 1).repeat_interleave(repeat, dim=0)
            v = v.transpose(0, 1).repeat_interleave(repeat, dim=0)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale + causal
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v).transpose(0, 1).reshape(seq_len, cfg.query_width)
            hidden = residual + (attn @ weights_fp32[f"{prefix}.self_attn.o_proj.weight"].T)

            residual = hidden
            h = rms_norm(hidden, weights_fp32[f"{prefix}.post_attention_layernorm.weight"])
            gate = F.silu(h @ weights_fp32[f"{prefix}.mlp.gate_proj.weight"].T)
            up = h @ weights_fp32[f"{prefix}.mlp.up_proj.weight"].T
            hidden = residual + ((gate * up) @ weights_fp32[f"{prefix}.mlp.down_proj.weight"].T)
        if not cfg.skip_loop_final_norm or loop_idx == cfg.num_loops - 1:
            hidden = rms_norm(hidden, norm_w)

    lm_w = (
        weights_fp32["model.embed_tokens.weight"]
        if cfg.tie_word_embeddings
        else weights_fp32["lm_head.weight"]
    )
    return hidden @ lm_w.T


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_trt_multichunk_prefill_and_max_cache_extent_matches_pytorch(monkeypatch) -> None:
    import numpy as np

    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    from families.nanbeige import graph as graph_mod
    from families.nanbeige.config import PREFILL_CHUNK, read_config, tensor_shapes
    from families.nanbeige.graph import build_engine

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT engine boundary test")

    capacity = PREFILL_CHUNK + 8  # 72: crosses 64-token prefill chunk and tests max KV extent
    cfg = read_config(
        {
            "model_type": "nanbeige",
            "architectures": ["NanbeigeForCausalLM"],
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 2,
            "num_loops": 2,
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
            "skip_loop_final_norm": False,
        },
        capacity,
    )
    rng = torch.Generator().manual_seed(2026)
    weights_bf16: dict[str, torch.Tensor] = {}
    weights_u16: dict[str, np.ndarray] = {}
    for name, shape in tensor_shapes(cfg).items():
        if name.endswith("norm.weight"):
            t = (1.0 + 0.05 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
        else:
            t = (0.25 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
        weights_bf16[name] = t
        weights_u16[name] = t.view(torch.uint16).numpy()

    tokens = torch.randint(0, cfg.vocab, (capacity,), generator=rng, dtype=torch.int64)
    ref_logits = _torch_looped_reference(cfg, weights_bf16, tokens, mask_shift=0).numpy()
    kv_expected_shape = (1, cfg.kv_heads, capacity, cfg.head_dim)
    stream = torch.cuda.current_stream()

    def rel_l2(got: np.ndarray, expected: np.ndarray) -> float:
        return float(np.linalg.norm(got - expected) / max(float(np.linalg.norm(expected)), 1e-12))

    rel_l2_limit = 0.08

    def run_engine(plan: bytes, all_rows: bool) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        assert engine.get_tensor_dtype("logits") == trt.float32
        for layer_idx in range(cfg.kv_layers):
            assert engine.get_tensor_dtype(f"present_k_{layer_idx}") == trt.bfloat16
            assert engine.get_tensor_dtype(f"present_v_{layer_idx}") == trt.bfloat16

        prefill_ctx = engine.create_execution_context()
        decode_ctx = engine.create_execution_context()
        assert prefill_ctx.set_optimization_profile_async(0, stream.cuda_stream)
        assert decode_ctx.set_optimization_profile_async(1, stream.cuda_stream)
        stream.synchronize()

        kv_k = [
            torch.zeros(kv_expected_shape, dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.kv_layers)
        ]
        kv_v = [
            torch.zeros(kv_expected_shape, dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.kv_layers)
        ]

        def run_step(ctx, chunk_tokens: torch.Tensor, past_len: int) -> np.ndarray:
            seq_len = int(chunk_tokens.shape[0])
            valid_len = past_len + seq_len
            active_rows = min(((valid_len + 31) // 32) * 32, capacity)
            tok_gpu = chunk_tokens.to(dtype=torch.int32, device="cuda").contiguous()
            pos_gpu = torch.arange(past_len, valid_len, dtype=torch.int32, device="cuda")
            write_gpu = torch.tensor([past_len], dtype=torch.int32, device="cuda")
            valid_gpu = torch.tensor([valid_len], dtype=torch.int32, device="cuda")
            key_pos_gpu = torch.arange(active_rows, dtype=torch.int32, device="cuda")

            assert ctx.set_input_shape("token_id", (seq_len,))
            assert ctx.set_input_shape("position_id", (seq_len,))
            assert ctx.set_input_shape("key_positions", (active_rows,))
            expected_logits_shape = (seq_len, cfg.vocab) if all_rows else (1, cfg.vocab)
            assert tuple(ctx.get_tensor_shape("logits")) == expected_logits_shape
            for layer_idx in range(cfg.kv_layers):
                assert tuple(ctx.get_tensor_shape(f"present_k_{layer_idx}")) == kv_expected_shape
                assert tuple(ctx.get_tensor_shape(f"present_v_{layer_idx}")) == kv_expected_shape

            logits_gpu = torch.empty(expected_logits_shape, dtype=torch.float32, device="cuda")
            assert ctx.set_tensor_address("token_id", tok_gpu.data_ptr())
            assert ctx.set_tensor_address("position_id", pos_gpu.data_ptr())
            assert ctx.set_tensor_address("cache_write_indices", write_gpu.data_ptr())
            assert ctx.set_tensor_address("key_value_lengths", valid_gpu.data_ptr())
            assert ctx.set_tensor_address("key_positions", key_pos_gpu.data_ptr())
            assert ctx.set_tensor_address("logits", logits_gpu.data_ptr())
            for layer_idx in range(cfg.kv_layers):
                assert ctx.set_tensor_address(f"cache_k_{layer_idx}", kv_k[layer_idx].data_ptr())
                assert ctx.set_tensor_address(f"cache_v_{layer_idx}", kv_v[layer_idx].data_ptr())
                assert ctx.set_tensor_address(f"present_k_{layer_idx}", kv_k[layer_idx].data_ptr())
                assert ctx.set_tensor_address(f"present_v_{layer_idx}", kv_v[layer_idx].data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            out = logits_gpu.cpu().numpy()
            assert np.all(np.isfinite(out))
            return out

        out_c0 = run_step(prefill_ctx, tokens[:PREFILL_CHUNK], 0)
        out_c1 = run_step(prefill_ctx, tokens[PREFILL_CHUNK : PREFILL_CHUNK + 4], PREFILL_CHUNK)
        decode_outs = [
            run_step(decode_ctx, tokens[pos : pos + 1], pos)[0]
            for pos in range(PREFILL_CHUNK + 4, capacity)
        ]
        return out_c0, out_c1, decode_outs

    def assert_engine_matches(plan: bytes, all_rows: bool) -> None:
        out_c0, out_c1, decode_outs = run_engine(plan, all_rows=all_rows)
        if all_rows:
            for row in range(PREFILL_CHUNK):
                assert rel_l2(out_c0[row], ref_logits[row]) < rel_l2_limit
            for row in range(4):
                assert rel_l2(out_c1[row], ref_logits[PREFILL_CHUNK + row]) < rel_l2_limit
        else:
            assert rel_l2(out_c0[0], ref_logits[PREFILL_CHUNK - 1]) < rel_l2_limit
            assert rel_l2(out_c1[0], ref_logits[PREFILL_CHUNK + 3]) < rel_l2_limit
        for offset, out_dec in enumerate(decode_outs):
            pos = PREFILL_CHUNK + 4 + offset
            assert rel_l2(out_dec, ref_logits[pos]) < rel_l2_limit
            assert int(np.argmax(out_dec)) == int(np.argmax(ref_logits[pos]))

    # 1. Production engine (last-row logits) matches FP32 reference across multi-chunk + max extent.
    assert_engine_matches(build_engine(cfg, weights_u16, verbose=False), all_rows=False)

    # 2. All-row test engine checks every prefill row (0..67) and decode steps (68..71).
    monkeypatch.setattr(graph_mod, "_last_row", lambda net, tensor, width: tensor)
    assert_engine_matches(build_engine(cfg, weights_u16, verbose=False), all_rows=True)

    # 3. Negative control: shifted TensorRT plans must execute cleanly with finite logits and
    # exceed the shared rel_l2_limit on at least one prefill row.
    def make_shifted_masks(shift: int):
        def _shifted(net, token_id, cache_write_indices, key_value_lengths, key_positions):
            network = net.network
            query_count = network.add_shape(token_id).get_output(0)
            query_iota = network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
            query_iota.set_input(0, query_count)
            query_iota.set_input(1, net.constant(np.array(0, dtype=np.int32)))
            query_iota.set_input(2, net.constant(np.array([1], dtype=np.int32)))
            limits = net.add(
                net.add(query_iota.get_output(0), cache_write_indices),
                net.constant(np.array([1 + shift], dtype=np.int32)),
            )
            limits = net.binary(
                limits, net.constant(np.array([1], dtype=np.int32)), trt.ElementWiseOperation.MAX
            )
            limits = net.reshape(limits, (1, 1, 1, -1, 1))
            keys = net.reshape(key_positions, (1, 1, 1, 1, -1))
            causal = net.binary(keys, limits, trt.ElementWiseOperation.LESS)
            active = net.binary(
                keys,
                net.reshape(key_value_lengths, (1, 1, 1, 1, 1)),
                trt.ElementWiseOperation.LESS,
            )
            mask = net.binary(causal, active, trt.ElementWiseOperation.AND)
            rows = net.binary(
                net.reshape(key_positions, (1, 1, 1, -1, 1)),
                net.reshape(key_value_lengths, (1, 1, 1, 1, 1)),
                trt.ElementWiseOperation.LESS,
            )
            return mask, rows

        return _shifted

    for shift in (-1, 1):
        with monkeypatch.context() as mp:
            mp.setattr(graph_mod, "_attention_masks", make_shifted_masks(shift))
            bad_plan = build_engine(cfg, weights_u16, verbose=False)
        bad_c0, bad_c1, _ = run_engine(bad_plan, all_rows=True)
        prefill_errors = [rel_l2(bad_c0[row], ref_logits[row]) for row in range(PREFILL_CHUNK)]
        prefill_errors.extend(
            rel_l2(bad_c1[row], ref_logits[PREFILL_CHUNK + row]) for row in range(4)
        )
        assert max(prefill_errors) >= rel_l2_limit


@pytest.mark.gpu
@pytest.mark.trt
def test_attention_rounds_softmax_probabilities_to_bf16_before_value_matmul() -> None:
    import ml_dtypes
    import numpy as np

    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    from families.nanbeige.config import read_config
    from families.nanbeige.graph import _attention, _Network

    cfg = read_config(
        {
            "model_type": "nanbeige",
            "architectures": ["NanbeigeForCausalLM"],
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "num_hidden_layers": 1,
            "num_loops": 1,
            "vocab_size": 16,
            "max_position_embeddings": 16,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        16,
    )
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)

    q_in = network.add_input("q", trt.bfloat16, (1, 1, 1, 4))
    k_in = network.add_input("k", trt.bfloat16, (1, 1, 3, 4))
    v_in = network.add_input("v", trt.bfloat16, (1, 1, 3, 4))
    mask_in = network.add_input("mask", trt.bool, (1, 1, 1, 1, 3))
    rows_in = network.add_input("rows", trt.bool, (1, 1, 1, 3, 1))
    out = _attention(net, cfg, q_in, k_in, v_in, (mask_in, rows_in))
    out.name = "context"
    network.mark_output(out)

    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(bytes(plan))
    assert engine is not None
    ctx = engine.create_execution_context()

    stream = torch.cuda.current_stream()
    q_gpu = torch.zeros((1, 1, 1, 4), dtype=torch.bfloat16, device="cuda")
    k_gpu = torch.zeros((1, 1, 3, 4), dtype=torch.bfloat16, device="cuda")
    v_host = np.zeros((1, 1, 3, 4), dtype=ml_dtypes.bfloat16)
    v_host[0, 0, :, 0] = np.array([1.0, 1.0, 0.5], dtype=ml_dtypes.bfloat16)
    v_gpu = torch.from_numpy(v_host.view(np.uint16)).view(torch.bfloat16).to("cuda")
    mask_gpu = torch.ones((1, 1, 1, 1, 3), dtype=torch.bool, device="cuda")
    rows_gpu = torch.ones((1, 1, 1, 3, 1), dtype=torch.bool, device="cuda")
    out_gpu = torch.empty((1, 1, 1, 4), dtype=torch.bfloat16, device="cuda")

    assert ctx.set_tensor_address("q", q_gpu.data_ptr())
    assert ctx.set_tensor_address("k", k_gpu.data_ptr())
    assert ctx.set_tensor_address("v", v_gpu.data_ptr())
    assert ctx.set_tensor_address("mask", mask_gpu.data_ptr())
    assert ctx.set_tensor_address("rows", rows_gpu.data_ptr())
    assert ctx.set_tensor_address("context", out_gpu.data_ptr())
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    got = float(out_gpu[0, 0, 0, 0].float().item())
    assert got == 0.8359375, f"Expected BF16-rounded softmax*V result 0.8359375, got {got}"
