# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TRT numerical parity tests against transformers DeepseekV4ForCausalLM.

Exercises all three attention layer types (sliding, CSA with overlap + Lightning Indexer,
HCA), both MoE routing types (hash_moe + topk moe), mHC Sinkhorn residual streams,
interleaved partial RoPE (plain + YaRN + inverse output RoPE), and native MXFP4/block-FP8
weight packing.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build

from families.deepseek_v4.tests.test_tokenizer_assets import _minimal_tokenizer_json


def _write_tokenizer_files(root: Path, eos_id: int) -> None:
    tok = _minimal_tokenizer_json()
    (root / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": {"__type": "AddedToken", "content": "<｜begin▁of▁sentence｜>"},
                "eos_token": {"__type": "AddedToken", "content": "<｜end▁of▁sentence｜>"},
            }
        ),
        encoding="utf-8",
    )
    (root / "generation_config.json").write_text(
        json.dumps({"eos_token_id": eos_id}), encoding="utf-8"
    )


def _tiny_hf_config() -> dict:
    return {
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "vocab_size": 261,
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "q_lora_rank": 64,
        "qk_rope_head_dim": 16,
        "o_groups": 2,
        "o_lora_rank": 64,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 4,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 2,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.0,
        },
        "layer_types": [
            "sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
        ],
        "compress_rates": {
            "compressed_sparse_attention": 2,
            "heavily_compressed_attention": 4,
        },
        "mlp_layer_types": ["hash_moe", "moe", "moe"],
        "tie_word_embeddings": False,
    }


def _create_tiny_hf_checkpoint(tmp_path: Path):
    import torch
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

    torch.manual_seed(42)
    raw = _tiny_hf_config()
    raw["initializer_range"] = 0.05
    cfg = DeepseekV4Config(**raw)
    model = DeepseekV4ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    # Populate deterministic tid2eid and non-zero sinks / biases.
    with torch.no_grad():
        tid = torch.arange(cfg.vocab_size * cfg.num_experts_per_tok, dtype=torch.long) % cfg.n_routed_experts
        model.model.layers[0].mlp.gate.tid2eid.copy_(tid.view(cfg.vocab_size, cfg.num_experts_per_tok))
        gen = torch.Generator().manual_seed(1234)
        for layer in model.model.layers:
            layer.self_attn.sinks.uniform_(-0.5, 0.5, generator=gen)
            if hasattr(layer.self_attn.compressor, "position_bias"):
                layer.self_attn.compressor.position_bias.uniform_(-0.2, 0.2, generator=gen)
            if hasattr(layer.self_attn.compressor, "indexer"):
                layer.self_attn.compressor.indexer.position_bias.uniform_(-0.2, 0.2, generator=gen)
            if hasattr(layer.mlp.gate, "e_score_correction_bias"):
                layer.mlp.gate.e_score_correction_bias.uniform_(-0.1, 0.1, generator=gen)

        # Scale lm_head rows distinctly so random-init logits have realistic top-1 margins
        # (avoiding 1-ULP BF16 ties across unrelated tokens during autoregressive steps).
        row_scales = torch.linspace(0.5, 2.0, cfg.vocab_size, dtype=torch.bfloat16).unsqueeze(1)
        model.lm_head.weight.mul_(row_scales)
        model.lm_head.weight[42].mul_(4.0)
        model.lm_head.weight[100].mul_(3.5)

    from safetensors.torch import save_file

    ckpt_dir = tmp_path / "tiny_hf_ckpt"
    ckpt_dir.mkdir()
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, ckpt_dir / "model.safetensors")
    (ckpt_dir / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    _write_tokenizer_files(ckpt_dir, eos_id=259)
    return ckpt_dir, model


def _run_native_cli(bundle: Path, prompt: str, max_new: int) -> dict:
    binary = os.environ["TRTMC_BINARY"]
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    res = subprocess.run(
        [
            binary,
            "run",
            str(bundle),
            "--runtime-root",
            runtime,
            "--task",
            "text_continuation",
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(max_new),
            "--top-k",
            "1",
            "--temperature",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    return json.loads(res.stdout)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_all_layer_types_exact_parity_with_transformers(tmp_path: Path) -> None:
    import torch
    from tokenizers import Tokenizer
    from transformers import GenerationConfig

    ckpt_dir, ref_model = _create_tiny_hf_checkpoint(tmp_path)
    bundle = tmp_path / "tiny.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_dir,
            output_path=bundle,
            family="deepseek_v4",
            task="text_continuation",
            precision="bf16",
            max_sequence_length=32,
            tensor_parallel_size=1,
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0

    # Prompt has > 8 tokens so sliding_window (4), CSA (2), HCA (4), and index_topk (2) all trigger.
    prompt = "abc abc abc abc 123456"
    max_new = 6
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    prompt_ids = tok.encode(prompt, add_special_tokens=True).ids
    assert len(prompt_ids) >= 9

    ref_model = ref_model.to("cuda").eval()
    with torch.inference_mode():
        out = ref_model.generate(
            torch.tensor([prompt_ids], dtype=torch.long, device="cuda"),
            generation_config=GenerationConfig(
                do_sample=False,
                max_new_tokens=max_new,
                eos_token_id=259,
                pad_token_id=259,
            ),
        )
    ref_ids = out[0, len(prompt_ids) :].tolist()
    del ref_model
    torch.cuda.empty_cache()

    native = _run_native_cli(bundle, prompt, max_new)
    assert native["token_ids"] == ref_ids


@pytest.mark.gpu
@pytest.mark.trt
def test_packed_mxfp4_and_block_fp8_engine_stays_compact_and_accurate(tmp_path: Path) -> None:
    """Verify native MXFP4 expert gather + block-FP8 plan matches dequantized math and stays packed."""
    import tensorrt as trt
    import torch

    from families.deepseek_v4.checkpoint import BlockFP8Weight, MXFP4ExpertStack
    from families.deepseek_v4.graph import _Graph
    from families.deepseek_v4.quantization import (
        dequantize_block_fp8_numpy,
        dequantize_mxfp4_numpy,
        e2m1_byte_lut,
        e8m0_scale_lut,
        gather_mxfp4_experts_bf16,
        linear_bf16_or_fp8,
        make_runtime_one,
    )

    rng = np.random.default_rng(99)
    num_experts, out_d, in_d, top_k = 32, 256, 256, 2
    packed = rng.integers(0, 256, size=(num_experts, out_d, in_d // 2), dtype=np.uint8)
    scale = rng.integers(123, 130, size=(num_experts, out_d, in_d // 32), dtype=np.uint8)
    stack = MXFP4ExpertStack(packed=packed, scale=scale)

    fp8_w = rng.standard_normal((out_d, in_d)).astype(np.float32).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    fp8_s = rng.integers(124, 130, size=(out_d // 128, in_d // 128), dtype=np.uint8)
    blk = BlockFP8Weight(weight=fp8_w, scale=fp8_s, block_size=(128, 128))

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = 1
    cfg.clear_flag(trt.BuilderFlag.TF32)

    g = _Graph(net)
    x = net.add_input("x", trt.bfloat16, (1, in_d))
    ids = net.add_input("ids", trt.int32, (top_k,))
    r1 = make_runtime_one(g, ids)
    w_sel = gather_mxfp4_experts_bf16(g, stack, ids, g.const(e2m1_byte_lut()), g.const(e8m0_scale_lut()))
    y_moe = net.add_matrix_multiply(
        g.reshape(x, (1, 1, in_d)), trt.MatrixOperation.NONE, w_sel, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    y_fp8 = linear_bf16_or_fp8(g, x, blk, r1, trt.bfloat16)
    g.output(g.cast(y_moe, trt.float32), "y_moe")
    g.output(g.cast(y_fp8, trt.float32), "y_fp8")

    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None
    # Packed experts = 32*256*128 + 32*256*8 = 1.11 MB vs BF16 4.19 MB; plan must stay far below BF16.
    bf16_experts_bytes = num_experts * out_d * in_d * 2
    assert len(bytes(plan)) < bf16_experts_bytes

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    x_t = torch.randn((1, in_d), dtype=torch.bfloat16, device="cuda")
    ids_t = torch.tensor([3, 19], dtype=torch.int32, device="cuda")
    y_moe_out = torch.empty((top_k, 1, out_d), dtype=torch.float32, device="cuda")
    y_fp8_out = torch.empty((1, out_d), dtype=torch.float32, device="cuda")
    ctx.set_tensor_address("x", x_t.data_ptr())
    ctx.set_tensor_address("ids", ids_t.data_ptr())
    ctx.set_tensor_address("y_moe", y_moe_out.data_ptr())
    ctx.set_tensor_address("y_fp8", y_fp8_out.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    w_ref_all = dequantize_mxfp4_numpy(packed, scale)
    w_ref_sel = torch.from_numpy(w_ref_all[[3, 19]]).to(device="cuda", dtype=torch.bfloat16)
    ref_moe = torch.matmul(x_t.view(1, 1, in_d), w_ref_sel.transpose(-1, -2)).float()
    torch.testing.assert_close(y_moe_out, ref_moe, atol=1e-1, rtol=1e-2)

    w_fp8_ref = torch.from_numpy(dequantize_block_fp8_numpy(blk)).to(device="cuda", dtype=torch.bfloat16)
    ref_fp8 = torch.matmul(x_t, w_fp8_ref.T).float()
    torch.testing.assert_close(y_fp8_out, ref_fp8, atol=1e-1, rtol=1e-2)


@pytest.mark.gpu
@pytest.mark.trt
def test_numerical_guards_production_attention_swiglu_softplus_and_fp32_head(tmp_path: Path) -> None:
    """Exercise production graph helpers: d=512 pre-scaled attention + 0*Inf mask, swiglu_limit=0, softplus tail, FP32 LM head."""
    import tensorrt as trt
    import torch
    from safetensors.torch import save_file

    from families.deepseek_v4.checkpoint import DeepseekV4Checkpoint
    from families.deepseek_v4.config import load_config
    from families.deepseek_v4.graph import (
        _Graph,
        _attention,
        _clamped_swiglu,
        _stable_sqrt_softplus,
        compute_rope_tables,
        define_stage,
    )
    from families.deepseek_v4.quantization import make_runtime_one

    # 1. Production _stable_sqrt_softplus (-20 vs -30) and _clamped_swiglu(limit=0.0)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    bcfg = builder.create_builder_config()
    bcfg.builder_optimization_level = 1
    bcfg.clear_flag(trt.BuilderFlag.TF32)
    g = _Graph(net)
    r_in = net.add_input("router_logits", trt.float32, (1, 4))
    g.output(_stable_sqrt_softplus(g, r_in), "router_scores")
    sw_g = net.add_input("sw_g", trt.bfloat16, (1, 4))
    sw_u = net.add_input("sw_u", trt.bfloat16, (1, 4))
    g.output(_clamped_swiglu(g, sw_g, sw_u, 0.0), "sw_zero")
    plan = builder.build_serialized_network(net, bcfg)
    assert plan is not None
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = eng.create_execution_context()
    r_t = torch.tensor([[-20.0, -30.0, 0.0, 20.0]], dtype=torch.float32, device="cuda")
    sw_gt = torch.tensor([[5.0, -2.0, 1.0, 3.0]], dtype=torch.bfloat16, device="cuda")
    sw_ut = torch.tensor([[4.0, -3.0, 2.0, 1.0]], dtype=torch.bfloat16, device="cuda")
    r_out = torch.empty((1, 4), dtype=torch.float32, device="cuda")
    sw_out = torch.empty((1, 4), dtype=torch.bfloat16, device="cuda")
    for k, t in [("router_logits", r_t), ("sw_g", sw_gt), ("sw_u", sw_ut), ("router_scores", r_out), ("sw_zero", sw_out)]:
        ctx.set_tensor_address(k, t.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert r_out[0, 0].item() > r_out[0, 1].item() > 0.0
    assert torch.equal(sw_out, torch.zeros_like(sw_out))

    # 2. Production define_stage() FP32 LM head executes and resolves sub-BF16-ULP differences
    #    (100.0 vs 100.05) rather than collapsing both logits to the same BF16 value.
    ckpt_dir, ref_bf16 = _create_tiny_hf_checkpoint(tmp_path)
    sd = {k: v.detach().cpu().contiguous() for k, v in ref_bf16.state_dict().items()}
    sd["lm_head.weight"].zero_()
    sd["lm_head.weight"][0, 0] = torch.tensor(100.0, dtype=torch.bfloat16)
    sd["lm_head.weight"][1, 0] = torch.tensor(100.0, dtype=torch.bfloat16)
    sd["lm_head.weight"][1, 1] = torch.tensor(0.05, dtype=torch.bfloat16)
    sd["model.norm.weight"].fill_(1.0)
    # Zero out the last layer's attn & ffn residual contributions so collapsed stream equals input.
    lp = f"model.layers.{ref_bf16.config.num_hidden_layers - 1}"
    sd[f"{lp}.self_attn.o_b_proj.weight"].zero_()
    sd[f"{lp}.mlp.shared_experts.down_proj.weight"].zero_()
    sd[f"{lp}.mlp.experts.down_proj"].zero_()
    save_file(sd, ckpt_dir / "model.safetensors")

    cfg = load_config(ckpt_dir)
    with DeepseekV4Checkpoint(ckpt_dir, cfg) as ckpt:
        net2 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        bcfg2 = builder.create_builder_config()
        bcfg2.builder_optimization_level = 1
        bcfg2.clear_flag(trt.BuilderFlag.TF32)
        g2 = define_stage(net2, cfg, ckpt, cfg.num_hidden_layers - 1, cfg.num_hidden_layers, 16)
        plan2 = builder.build_serialized_network(net2, bcfg2)
        del g2
        assert plan2 is not None
        eng2 = trt.Runtime(logger).deserialize_cuda_engine(plan2)
        ctx2 = eng2.create_execution_context()
        h2 = torch.zeros((1, cfg.hc_mult, cfg.hidden_size), dtype=torch.bfloat16, device="cuda")
        h2[0, :, 0] = 1.0
        h2[0, :, 1] = 1.0
        last_l = cfg.num_hidden_layers - 1
        max_hca2 = 16 // cfg.hca_compress_rate
        logits2 = torch.empty((1, cfg.vocab_size), dtype=torch.float32, device="cuda")
        b2 = {
            "hidden": h2,
            "position_id": torch.zeros((1,), dtype=torch.int32, device="cuda"),
            "sliding_mask": torch.tensor([[float("-inf")] * (cfg.sliding_window - 1) + [0.0]], dtype=torch.float32, device="cuda"),
            "hca_mask": torch.full((1, max_hca2 + 1), float("-inf"), dtype=torch.float32, device="cuda"),
            "hca_emit_pos": torch.zeros((1,), dtype=torch.int32, device="cuda"),
            f"sliding_kv_{last_l}": torch.zeros((cfg.sliding_window - 1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"present_kv_{last_l}": torch.empty((1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_cache_{last_l}": torch.zeros((max_hca2, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_buf_kv_{last_l}": torch.zeros((cfg.hca_compress_rate - 1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_buf_gate_{last_l}": torch.zeros((cfg.hca_compress_rate - 1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_step_kv_{last_l}": torch.empty((1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_step_gate_{last_l}": torch.empty((1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            f"comp_emitted_kv_{last_l}": torch.empty((1, cfg.head_dim), dtype=torch.bfloat16, device="cuda"),
            "logits": logits2,
        }
        for k, t in b2.items():
            ctx2.set_tensor_address(k, t.data_ptr())
        assert ctx2.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert logits2[0, 1].item() > logits2[0, 0].item()

        # 3. Production _attention at head_dim=512 with Inf in masked KV slot AND finite large
        #    active KV slot whose unscaled 512-wide dot product would overflow FP32 without Q prescaling.
        raw512 = _tiny_hf_config()
        raw512.update({"head_dim": 512, "num_hidden_layers": 1, "layer_types": ["sliding_attention"], "mlp_layer_types": ["moe"]})
        d512 = tmp_path / "d512"
        d512.mkdir()
        (d512 / "config.json").write_text(json.dumps(raw512), encoding="utf-8")
        from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

        m512 = DeepseekV4ForCausalLM(DeepseekV4Config(**raw512)).to(torch.bfloat16).eval()
        save_file({k: v.detach().cpu().contiguous() for k, v in m512.state_dict().items()}, d512 / "model.safetensors")
        cfg512 = load_config(d512)
        with DeepseekV4Checkpoint(d512, cfg512) as ckpt512:
            net3 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
            bcfg3 = builder.create_builder_config()
            bcfg3.builder_optimization_level = 1
            bcfg3.clear_flag(trt.BuilderFlag.TF32)
            g3 = _Graph(net3)
            x3 = net3.add_input("x", trt.bfloat16, (1, cfg512.hidden_size))
            p3 = net3.add_input("pos", trt.int32, (1,))
            sm3 = net3.add_input("sm", trt.float32, (1, cfg512.sliding_window))
            r1 = make_runtime_one(g3, p3)
            mc, ms = compute_rope_tables(cfg512.main_rope, cfg512.qk_rope_head_dim, 16)
            cc, cs = compute_rope_tables(cfg512.compress_rope, cfg512.qk_rope_head_dim, 16)
            y3 = _attention(
                g3, ckpt512, cfg512, 0, x3, p3, sm3, None, None, None, None,
                (g3.const(mc), g3.const(ms)), (g3.const(cc), g3.const(cs)), 1, 1, r1,
            )
            g3.output(y3, "y")
            plan3 = builder.build_serialized_network(net3, bcfg3)
            del g3
            assert plan3 is not None
            eng3 = trt.Runtime(logger).deserialize_cuda_engine(plan3)
            ctx3 = eng3.create_execution_context()
            x3_t = torch.ones((1, cfg512.hidden_size), dtype=torch.bfloat16, device="cuda")
            p3_t = torch.zeros((1,), dtype=torch.int32, device="cuda")
            # Slot 0: masked Inf KV; Slot 1: large finite KV; Slot 3: current token.
            sm3_t = torch.tensor([[float("-inf"), 0.0, float("-inf"), 0.0]], dtype=torch.float32, device="cuda")
            skv3_t = torch.zeros((cfg512.sliding_window - 1, 512), dtype=torch.bfloat16, device="cuda")
            skv3_t[0].fill_(float("inf"))
            skv3_t[1].fill_(1.0e20)
            pkv3_t = torch.empty((1, 512), dtype=torch.bfloat16, device="cuda")
            y3_t = torch.empty((1, cfg512.hidden_size), dtype=torch.bfloat16, device="cuda")
            for k, t in [
                ("x", x3_t), ("pos", p3_t), ("sm", sm3_t), ("sliding_kv_0", skv3_t),
                ("present_kv_0", pkv3_t), ("y", y3_t),
            ]:
                ctx3.set_tensor_address(k, t.data_ptr())
            assert ctx3.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            assert torch.isfinite(y3_t.float()).all()


@pytest.mark.gpu
@pytest.mark.trt
def test_per_step_fp32_oracle_parity_and_boundary_negative_control(tmp_path: Path) -> None:
    """Verify per-row logits across sliding/CSA/HCA boundaries match a continuous FP32 oracle and detect +-1 window drift."""
    import tensorrt as trt
    import torch
    from safetensors.torch import save_file
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

    from families.deepseek_v4.checkpoint import DeepseekV4Checkpoint
    from families.deepseek_v4.config import load_config
    from families.deepseek_v4.graph import define_stage

    # Use n_routed_experts == num_experts_per_tok == 2 so MoE routing is continuous (no random-init
    # top-k expert flip between BF16 and FP32), isolating attention/compressor boundary fidelity.
    torch.manual_seed(42)
    raw = _tiny_hf_config()
    raw["initializer_range"] = 0.05
    raw["n_routed_experts"] = 2
    raw["num_experts_per_tok"] = 2
    cfg_hf = DeepseekV4Config(**raw)
    ref_bf16 = DeepseekV4ForCausalLM(cfg_hf).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        tid = torch.arange(cfg_hf.vocab_size * 2, dtype=torch.long) % 2
        ref_bf16.model.layers[0].mlp.gate.tid2eid.copy_(tid.view(cfg_hf.vocab_size, 2))
        gen = torch.Generator().manual_seed(1234)
        for layer in ref_bf16.model.layers:
            layer.self_attn.sinks.uniform_(-0.5, 0.5, generator=gen)
            if hasattr(layer.self_attn.compressor, "position_bias"):
                layer.self_attn.compressor.position_bias.uniform_(-0.2, 0.2, generator=gen)
            if hasattr(layer.self_attn.compressor, "indexer"):
                layer.self_attn.compressor.indexer.position_bias.uniform_(-0.2, 0.2, generator=gen)
            if hasattr(layer.mlp.gate, "e_score_correction_bias"):
                layer.mlp.gate.e_score_correction_bias.uniform_(-0.1, 0.1, generator=gen)
    ckpt_dir = tmp_path / "cont_ckpt"
    ckpt_dir.mkdir()
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_bf16.state_dict().items()}, ckpt_dir / "model.safetensors")
    (ckpt_dir / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    _write_tokenizer_files(ckpt_dir, eos_id=259)

    ref_fp32 = DeepseekV4ForCausalLM(DeepseekV4Config(**raw)).float().eval()
    ref_fp32.load_state_dict({k: v.float() for k, v in ref_bf16.state_dict().items()})
    ref_fp32 = ref_fp32.to("cuda")

    cfg = load_config(ckpt_dir)
    with DeepseekV4Checkpoint(ckpt_dir, cfg) as ckpt:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        bcfg = builder.create_builder_config()
        bcfg.builder_optimization_level = 1
        bcfg.clear_flag(trt.BuilderFlag.TF32)
        g_keep = define_stage(net, cfg, ckpt, 0, cfg.num_hidden_layers, 16)
        plan = builder.build_serialized_network(net, bcfg)
        del g_keep
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        ctx = engine.create_execution_context()

        embed = torch.from_numpy(
            ckpt.get_bf16("embed.weight", "model.embed_tokens.weight").astype(np.float32)
        ).to(device="cuda", dtype=torch.bfloat16)
        tid2eid = torch.from_numpy(ckpt.get_tid2eid(0)).to(device="cuda", dtype=torch.int32)
    tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

    with torch.inference_mode():
        oracle_logits = ref_fp32(torch.tensor([tokens], dtype=torch.long, device="cuda")).logits[0]

    # Allocate exact state buffers and step token-by-token through TRT.
    win, d, idim = cfg.sliding_window, cfg.head_dim, cfg.index_head_dim
    max_csa, max_hca = 16 // cfg.csa_compress_rate, 16 // cfg.hca_compress_rate
    csa_r, hca_r = cfg.csa_compress_rate, cfg.hca_compress_rate
    bufs: dict[str, torch.Tensor] = {
        "hidden": torch.zeros((1, cfg.hc_mult, cfg.hidden_size), dtype=torch.bfloat16, device="cuda"),
        "position_id": torch.zeros((1,), dtype=torch.int32, device="cuda"),
        "sliding_mask": torch.zeros((1, win), dtype=torch.float32, device="cuda"),
        "csa_mask": torch.zeros((1, max_csa + 1), dtype=torch.float32, device="cuda"),
        "csa_emit_pos": torch.zeros((1,), dtype=torch.int32, device="cuda"),
        "hca_mask": torch.zeros((1, max_hca + 1), dtype=torch.float32, device="cuda"),
        "hca_emit_pos": torch.zeros((1,), dtype=torch.int32, device="cuda"),
        "hash_experts_0": torch.zeros((cfg.num_experts_per_tok,), dtype=torch.int32, device="cuda"),
        "logits": torch.zeros((1, cfg.vocab_size), dtype=torch.float32, device="cuda"),
    }
    for l in range(3):
        bufs[f"sliding_kv_{l}"] = torch.zeros((win - 1, d), dtype=torch.bfloat16, device="cuda")
        bufs[f"present_kv_{l}"] = torch.zeros((1, d), dtype=torch.bfloat16, device="cuda")
    bufs["comp_cache_1"] = torch.zeros((max_csa, d), dtype=torch.bfloat16, device="cuda")
    bufs["comp_buf_kv_1"] = torch.zeros((csa_r - 1, 2 * d), dtype=torch.bfloat16, device="cuda")
    bufs["comp_buf_gate_1"] = torch.zeros((csa_r - 1, 2 * d), dtype=torch.bfloat16, device="cuda")
    bufs["comp_prior_kv_1"] = torch.zeros((csa_r, d), dtype=torch.bfloat16, device="cuda")
    bufs["comp_prior_gate_1"] = torch.full((csa_r, d), float("-inf"), dtype=torch.float32, device="cuda")
    bufs["idx_cache_1"] = torch.zeros((max_csa, idim), dtype=torch.bfloat16, device="cuda")
    bufs["idx_buf_kv_1"] = torch.zeros((csa_r - 1, 2 * idim), dtype=torch.bfloat16, device="cuda")
    bufs["idx_buf_gate_1"] = torch.zeros((csa_r - 1, 2 * idim), dtype=torch.bfloat16, device="cuda")
    bufs["idx_prior_kv_1"] = torch.zeros((csa_r, idim), dtype=torch.bfloat16, device="cuda")
    bufs["idx_prior_gate_1"] = torch.full((csa_r, idim), float("-inf"), dtype=torch.float32, device="cuda")
    for k, sh, dt in [
        ("comp_step_kv_1", (1, 2 * d), torch.bfloat16),
        ("comp_step_gate_1", (1, 2 * d), torch.bfloat16),
        ("comp_emitted_kv_1", (1, d), torch.bfloat16),
        ("comp_emitted_ca_kv_1", (csa_r, d), torch.bfloat16),
        ("comp_emitted_ca_gate_1", (csa_r, d), torch.float32),
        ("idx_step_kv_1", (1, 2 * idim), torch.bfloat16),
        ("idx_step_gate_1", (1, 2 * idim), torch.bfloat16),
        ("idx_emitted_kv_1", (1, idim), torch.bfloat16),
        ("idx_emitted_ca_kv_1", (csa_r, idim), torch.bfloat16),
        ("idx_emitted_ca_gate_1", (csa_r, idim), torch.float32),
        ("comp_cache_2", (max_hca, d), torch.bfloat16),
        ("comp_buf_kv_2", (hca_r - 1, d), torch.bfloat16),
        ("comp_buf_gate_2", (hca_r - 1, d), torch.bfloat16),
        ("comp_step_kv_2", (1, d), torch.bfloat16),
        ("comp_step_gate_2", (1, d), torch.bfloat16),
        ("comp_emitted_kv_2", (1, d), torch.bfloat16),
    ]:
        bufs[k] = torch.zeros(sh, dtype=dt, device="cuda")
    for name, tensor in bufs.items():
        ctx.set_tensor_address(name, tensor.data_ptr())

    trt_rows = []
    for pos, tid in enumerate(tokens):
        bufs["hidden"][0] = embed[tid].unsqueeze(0).expand(cfg.hc_mult, -1)
        bufs["hash_experts_0"].copy_(tid2eid[tid])
        bufs["position_id"].fill_(pos)
        bufs["sliding_mask"].fill_(float("-inf"))
        bufs["sliding_mask"][0, : min(pos, win - 1)] = 0.0
        bufs["sliding_mask"][0, win - 1] = 0.0
        bufs["csa_mask"].fill_(float("-inf"))
        bufs["csa_mask"][0, : pos // csa_r] = 0.0
        if (pos + 1) % csa_r == 0:
            bufs["csa_mask"][0, max_csa] = 0.0
        bufs["csa_emit_pos"].fill_(max(0, pos + 1 - csa_r))
        bufs["hca_mask"].fill_(float("-inf"))
        bufs["hca_mask"][0, : pos // hca_r] = 0.0
        if (pos + 1) % hca_r == 0:
            bufs["hca_mask"][0, max_hca] = 0.0
        bufs["hca_emit_pos"].fill_(max(0, pos + 1 - hca_r))
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        trt_rows.append(bufs["logits"][0].clone())
        wslot = pos % (win - 1)
        for l in range(3):
            bufs[f"sliding_kv_{l}"][wslot].copy_(bufs[f"present_kv_{l}"][0])
        if pos % csa_r < csa_r - 1:
            bufs["comp_buf_kv_1"][pos % csa_r].copy_(bufs["comp_step_kv_1"][0])
            bufs["comp_buf_gate_1"][pos % csa_r].copy_(bufs["comp_step_gate_1"][0])
            bufs["idx_buf_kv_1"][pos % csa_r].copy_(bufs["idx_step_kv_1"][0])
            bufs["idx_buf_gate_1"][pos % csa_r].copy_(bufs["idx_step_gate_1"][0])
        else:
            bufs["comp_cache_1"][pos // csa_r].copy_(bufs["comp_emitted_kv_1"][0])
            bufs["idx_cache_1"][pos // csa_r].copy_(bufs["idx_emitted_kv_1"][0])
            bufs["comp_prior_kv_1"].copy_(bufs["comp_emitted_ca_kv_1"])
            bufs["comp_prior_gate_1"].copy_(bufs["comp_emitted_ca_gate_1"])
            bufs["idx_prior_kv_1"].copy_(bufs["idx_emitted_ca_kv_1"])
            bufs["idx_prior_gate_1"].copy_(bufs["idx_emitted_ca_gate_1"])
        if pos % hca_r < hca_r - 1:
            bufs["comp_buf_kv_2"][pos % hca_r].copy_(bufs["comp_step_kv_2"][0])
            bufs["comp_buf_gate_2"][pos % hca_r].copy_(bufs["comp_step_gate_2"][0])
        else:
            bufs["comp_cache_2"][pos // hca_r].copy_(bufs["comp_emitted_kv_2"][0])

    trt_logits = torch.stack(trt_rows, dim=0)
    cos_per_row = torch.nn.functional.cosine_similarity(trt_logits, oracle_logits, dim=-1)
    assert float(cos_per_row.min().item()) > 0.999

    # Negative controls: deliberate -1 and +1 sliding window mutations both fail the same 0.999 bound.
    for delta in (-1, 1):
        bad_raw = dict(raw, sliding_window=win + delta)
        bad_oracle = DeepseekV4ForCausalLM(DeepseekV4Config(**bad_raw)).float().eval()
        bad_oracle.load_state_dict({k: v.float() for k, v in ref_bf16.state_dict().items()})
        with torch.inference_mode():
            bad_logits = bad_oracle.to("cuda")(torch.tensor([tokens], dtype=torch.long, device="cuda")).logits[0]
        bad_cos = torch.nn.functional.cosine_similarity(trt_logits[win:], bad_logits[win:], dim=-1)
        assert float(bad_cos.min().item()) < 0.999
