# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU/TRT synthetic parity, chunked-attention boundary, and precision tests for Llama 4."""

from __future__ import annotations

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


def _tiny_config_dict(*, chunk_size: int = 4, floor_scale: int = 4) -> dict:
    return {
        "model_type": "llama4",
        "architectures": ["Llama4ForConditionalGeneration"],
        "boi_token_index": 260,
        "eoi_token_index": 261,
        "image_token_index": 262,
        "text_config": {
            "model_type": "llama4_text",
            "vocab_size": 280,
            "hidden_size": 32,
            "intermediate_size": 16,
            "intermediate_size_mlp": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "hidden_act": "silu",
            "attention_bias": False,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "num_experts_per_tok": 1,
            "num_local_experts": 2,
            "interleave_moe_layer_step": 1,
            "use_qk_norm": True,
            "no_rope_layers": [1, 1, 1, 0],
            "attention_chunk_size": chunk_size,
            "attn_temperature_tuning": True,
            "floor_scale": floor_scale,
            "attn_scale": 0.1,
            "bos_token_id": 256,
            "eos_token_id": [257],
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 1.0,
                "original_max_position_embeddings": 8,
            },
        },
        "vision_config": {
            "model_type": "llama4_vision_model",
            "hidden_size": 16,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 28,
            "patch_size": 14,
            "norm_eps": 1e-5,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 32,
            "projector_output_dim": 32,
            "vision_output_dim": 32,
            "multi_modal_projector_bias": False,
            "hidden_act": "gelu",
            "vision_feature_select_strategy": "default",
            "vision_feature_layer": -1,
            "rope_theta": 10000,
        },
    }


def _run_trt_plan(plan_bytes: bytes, inputs: dict, profile_idx: int = 0):
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    assert engine is not None
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    ctx.set_optimization_profile_async(profile_idx, stream)
    outputs = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            t = inputs[name].cuda().contiguous()
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
            inputs[name] = t
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(ctx.get_tensor_shape(name))
            trt_dt = engine.get_tensor_dtype(name)
            dt_map = {
                trt.bfloat16: torch.bfloat16,
                trt.float32: torch.float32,
                trt.int32: torch.int32,
            }
            if name.startswith("present_"):
                out = inputs["cache_" + name[len("present_") :]]
            else:
                out = torch.empty(shape, dtype=dt_map[trt_dt], device="cuda")
            ctx.set_tensor_address(name, out.data_ptr())
            outputs[name] = out
    assert ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    return outputs


def _build_plan_bytes(define, configure=None):
    import tensorrt as trt

    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    keep_alive = define(network)
    if configure is not None:
        configure(builder, options)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    del keep_alive
    return bytes(plan)


def _weights_from_hf(model):
    import ml_dtypes
    import torch

    bf16 = np.dtype(ml_dtypes.bfloat16)
    table = {}
    for name, param in model.state_dict().items():
        raw = (
            param.detach()
            .to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
        )
        table[name] = raw.view(bf16)
    return lambda key: table[key]


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_synthetic_vision_and_decoder_parity_with_transformers():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    from families.llama4.config import Llama4Config
    from families.llama4.decoder import add_stage_profiles, define_stage
    from families.llama4.graph import Graph
    from families.llama4.vision import define_vision

    torch.manual_seed(7)
    raw = _tiny_config_dict(chunk_size=4, floor_scale=4)
    cfg = Llama4Config.from_dict(raw)
    hf_cfg = transformers.Llama4Config(**raw)
    hf_model = (
        transformers.Llama4ForConditionalGeneration(hf_cfg)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    weights = _weights_from_hf(hf_model)

    # 1. Vision tower + pixel shuffle + adapter + multimodal projector parity
    def _def_vision(net):
        g = Graph(net, weights)
        define_vision(g, cfg)
        return g

    vision_plan = _build_plan_bytes(_def_vision)
    pixels = torch.randn((1, 3, 28, 28), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_vis = hf_model.multi_modal_projector(
            hf_model.vision_model(pixels).last_hidden_state.view(-1, cfg.vision.vision_output_dim)
        )
    trt_vis = _run_trt_plan(vision_plan, {"pixel_values": pixels})["image_features"]
    assert trt_vis.shape == ref_vis.shape == (1, cfg.text.hidden_size)
    assert trt_vis.dtype == torch.bfloat16 and ref_vis.dtype == torch.bfloat16
    assert torch.isfinite(trt_vis).all() and torch.isfinite(ref_vis).all()
    vis_err = (trt_vis.float() - ref_vis.float()).abs().max().item()
    assert vis_err < 0.05, f"Vision parity max abs diff {vis_err}"

    # 2. Multi-stage decoder (2 stages x 2 layers) across chunked-attention & floor_scale=4 boundaries
    capacity = 16
    stage_plans = []
    for start, end in ((0, 2), (2, 4)):

        def _def_stage(net, s=start, e=end):
            g = Graph(net, weights)
            define_stage(g, cfg.text, s, e, capacity)
            return g

        stage_plans.append(
            _build_plan_bytes(
                _def_stage,
                lambda b, o: add_stage_profiles(b, o, cfg.text, capacity),
            )
        )

    # Run 6-token prefill (crosses chunk_size=4 and floor_scale=4) + 2 decode steps.
    prompt_ids = torch.tensor([[256, 5, 12, 262, 19, 27]], device="cuda", dtype=torch.long)
    with torch.inference_mode():
        embeds = hf_model.get_input_embeddings()(prompt_ids).clone()
        embeds[0, 3] = ref_vis[0]
        ref_out = hf_model.language_model(inputs_embeds=embeds, use_cache=True)
        ref_logits_0 = ref_out.logits[0, -1].float()
        past = ref_out.past_key_values

    kv = {
        f"cache_{k}_{i}": torch.zeros((1, 2, capacity, 8), device="cuda", dtype=torch.bfloat16)
        for i in range(4)
        for k in ("k", "v")
    }

    def run_stages(hidden_rows: torch.Tensor, start_pos: int, profile_idx: int) -> torch.Tensor:
        rows = hidden_rows.shape[0]
        pos = torch.arange(start_pos, start_pos + rows, device="cuda", dtype=torch.int32)
        write_idx = torch.tensor([start_pos], device="cuda", dtype=torch.int32)
        valid_len = torch.tensor([start_pos + rows], device="cuda", dtype=torch.int32)
        key_pos = torch.arange(0, start_pos + rows, device="cuda", dtype=torch.int32)
        cur = hidden_rows
        for s_idx, (s_start, s_end) in enumerate(((0, 2), (2, 4))):
            inp = {
                "hidden": cur,
                "position_id": pos,
                "cache_write_indices": write_idx,
                "key_value_lengths": valid_len,
                "key_positions": key_pos,
            }
            for layer in range(s_start, s_end):
                inp[f"cache_k_{layer}"] = kv[f"cache_k_{layer}"]
                inp[f"cache_v_{layer}"] = kv[f"cache_v_{layer}"]
            out = _run_trt_plan(stage_plans[s_idx], inp, profile_idx=profile_idx)
            for layer in range(s_start, s_end):
                kv[f"cache_k_{layer}"] = out[f"present_k_{layer}"]
                kv[f"cache_v_{layer}"] = out[f"present_v_{layer}"]
            cur = out["logits"] if s_idx == 1 else out["next_hidden"]
        return cur[0]

    trt_logits_0 = run_stages(embeds[0], 0, profile_idx=0)
    assert trt_logits_0.shape == ref_logits_0.shape == (cfg.text.vocab_size,)
    assert trt_logits_0.dtype == torch.float32
    assert torch.isfinite(trt_logits_0).all() and torch.isfinite(ref_logits_0).all()
    err_prefill = (trt_logits_0 - ref_logits_0).abs().max().item()
    assert err_prefill < 0.08, f"Prefill logits max abs diff {err_prefill}"

    # Decode step at pos=6 (inside second chunk [4..7] and beyond floor_scale=4)
    next_tok = int(torch.argmax(ref_logits_0).item())
    next_id = torch.tensor([[next_tok]], device="cuda", dtype=torch.long)
    with torch.inference_mode():
        next_emb = hf_model.get_input_embeddings()(next_id)
        ref_dec = hf_model.language_model(
            inputs_embeds=next_emb,
            past_key_values=past,
            cache_position=torch.tensor([6], device="cuda"),
            use_cache=True,
        )
        ref_logits_1 = ref_dec.logits[0, -1].float()
    trt_logits_1 = run_stages(next_emb[0], 6, profile_idx=1)
    assert trt_logits_1.shape == ref_logits_1.shape == (cfg.text.vocab_size,)
    assert trt_logits_1.dtype == torch.float32
    assert torch.isfinite(trt_logits_1).all() and torch.isfinite(ref_logits_1).all()
    err_decode = (trt_logits_1 - ref_logits_1).abs().max().item()
    assert err_decode < 0.08, f"Decode logits max abs diff {err_decode}"


@pytest.mark.gpu
def test_extreme_bf16_norm_and_attention_stay_finite():
    """Extreme finite BF16 magnitudes (~1e30) must not overflow RMSNorm or LayerNorm."""
    torch = pytest.importorskip("torch")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    import tensorrt as trt

    from families.llama4.graph import Graph

    bf16 = np.dtype(ml_dtypes.bfloat16)
    w = {
        "n.weight": np.ones((16,), dtype=bf16),
        "n.bias": np.zeros((16,), dtype=bf16),
    }

    def define(net):
        g = Graph(net, lambda k: w[k])
        x = net.add_input("x", trt.bfloat16, (2, 16))
        g.output(g.rms_norm(x, "n", 1e-5), "rms")
        g.output(g.rms_norm_unweighted(x, 1e-5), "qk")
        g.output(g.layer_norm(x, "n", 1e-5), "ln")
        return g

    plan = _build_plan_bytes(define)
    extreme = torch.tensor([[1e30, -1e30] * 8, [0.0] * 16], device="cuda", dtype=torch.bfloat16)
    out = _run_trt_plan(plan, {"x": extreme})
    x64 = extreme.double()
    rms_ref = (x64 / torch.sqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-5)).float()
    centered = x64 - x64.mean(dim=-1, keepdim=True)
    ln_ref = (
        centered / torch.sqrt((centered * centered).mean(dim=-1, keepdim=True) + 1e-5)
    ).float()
    for name, ref in (("rms", rms_ref), ("qk", rms_ref), ("ln", ln_ref)):
        actual = out[name].float()
        assert torch.isfinite(actual).all(), f"{name} overflowed on extreme or zero BF16 input"
        assert actual[0].abs().max().item() > 0.5, f"{name} collapsed to zero"
        assert actual[1].abs().max().item() == 0.0, f"{name} zero row must remain zero"
        assert (actual - ref).abs().max().item() < 0.02, f"{name} diverged from stable FP64 ref"

    # Production define_stage final LM head must preserve distinct logits (256.0 vs 256.5) in FP32.
    from families.llama4.config import Llama4Config
    from families.llama4.decoder import add_stage_profiles, define_stage

    raw_lm = _tiny_config_dict(chunk_size=4, floor_scale=4)
    raw_lm["text_config"]["num_hidden_layers"] = 1
    raw_lm["text_config"]["no_rope_layers"] = [0]
    raw_lm["text_config"]["moe_layers"] = []
    raw_lm["text_config"]["intermediate_size_mlp"] = 16
    raw_lm["text_config"]["vocab_size"] = 4
    raw_lm["text_config"]["bos_token_id"] = 0
    raw_lm["text_config"]["eos_token_id"] = [1]
    raw_lm["boi_token_index"] = 1
    raw_lm["eoi_token_index"] = 2
    raw_lm["image_token_index"] = 3
    cfg_lm = Llama4Config.from_dict(raw_lm)
    lm_weights = {k: np.zeros(sh, dtype=bf16) for k, sh in cfg_lm.weight_shapes().items()}
    lm_weights["language_model.model.norm.weight"] = np.ones((32,), dtype=bf16)
    lm_weights["language_model.lm_head.weight"][0, 0] = 256.0
    lm_weights["language_model.lm_head.weight"][1, 0] = 256.0
    lm_weights["language_model.lm_head.weight"][1, 1] = 0.5

    def define_lm(net):
        g = Graph(net, lambda k: lm_weights[k])
        define_stage(g, cfg_lm.text, 0, 1, 8)
        return g

    lm_plan = _build_plan_bytes(define_lm, lambda b, o: add_stage_profiles(b, o, cfg_lm.text, 8))
    h_in = torch.zeros((1, 32), device="cuda", dtype=torch.bfloat16)
    h_in[0, 0] = 1.0
    h_in[0, 1] = 1.0
    logits = _run_trt_plan(
        lm_plan,
        {
            "hidden": h_in,
            "position_id": torch.tensor([0], device="cuda", dtype=torch.int32),
            "cache_write_indices": torch.tensor([0], device="cuda", dtype=torch.int32),
            "key_value_lengths": torch.tensor([1], device="cuda", dtype=torch.int32),
            "key_positions": torch.arange(8, device="cuda", dtype=torch.int32),
            "cache_k_0": torch.zeros((1, 2, 8, 8), device="cuda", dtype=torch.bfloat16),
            "cache_v_0": torch.zeros((1, 2, 8, 8), device="cuda", dtype=torch.bfloat16),
        },
        profile_idx=1,
    )["logits"]
    assert logits[0, 1].item() > logits[0, 0].item(), "Production FP32 LM head must break BF16 tie"

    # Active Q/K attention with finite 1e20 operands whose un-clamped Q@K^T would overflow FP32.
    raw_attn = _tiny_config_dict(chunk_size=4, floor_scale=4)
    raw_attn["text_config"]["num_hidden_layers"] = 2
    raw_attn["text_config"]["no_rope_layers"] = [0, 0]
    raw_attn["text_config"]["use_qk_norm"] = False
    raw_attn["text_config"]["moe_layers"] = []
    raw_attn["text_config"]["intermediate_size_mlp"] = 16
    cfg_attn = Llama4Config.from_dict(raw_attn)
    attn_w = {k: np.zeros(sh, dtype=bf16) for k, sh in cfg_attn.weight_shapes().items()}
    attn_w["language_model.model.layers.0.input_layernorm.weight"] = np.full(
        (32,), 1e20, dtype=bf16
    )
    attn_w["language_model.model.layers.0.self_attn.q_proj.weight"] = np.eye(32, dtype=bf16)
    attn_w["language_model.model.layers.0.self_attn.k_proj.weight"][:16, :16] = np.eye(
        16, dtype=bf16
    )
    attn_w["language_model.model.layers.0.self_attn.v_proj.weight"][:16, :16] = np.eye(
        16, dtype=bf16
    )
    attn_w["language_model.model.layers.0.self_attn.o_proj.weight"] = np.eye(32, dtype=bf16)

    def define_attn(net):
        g = Graph(net, lambda k: attn_w[k])
        define_stage(g, cfg_attn.text, 0, 1, 8)
        return g

    attn_plan = _build_plan_bytes(
        define_attn, lambda b, o: add_stage_profiles(b, o, cfg_attn.text, 8)
    )
    h_ext = torch.ones((2, 32), device="cuda", dtype=torch.bfloat16)
    h_ext[1, 0] = 2.0
    attn_out = _run_trt_plan(
        attn_plan,
        {
            "hidden": h_ext,
            "position_id": torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            "cache_write_indices": torch.tensor([0], device="cuda", dtype=torch.int32),
            "key_value_lengths": torch.tensor([2], device="cuda", dtype=torch.int32),
            "key_positions": torch.arange(8, device="cuda", dtype=torch.int32),
            "cache_k_0": torch.zeros((1, 2, 8, 8), device="cuda", dtype=torch.bfloat16),
            "cache_v_0": torch.zeros((1, 2, 8, 8), device="cuda", dtype=torch.bfloat16),
        },
        profile_idx=0,
    )["next_hidden"]
    assert torch.isfinite(attn_out).all(), "Extreme active Q/K attention overflowed FP32"
    attn_delta = (attn_out.float() - h_ext.float()).abs().max().item()
    assert attn_delta > 1.0, f"Extreme attention contribution collapsed (delta={attn_delta})"


@pytest.mark.gpu
def test_dense_chunked_attention_boundary_and_negative_controls():
    """Verify per-row chunked-attention parity across chunk_size=4 and prove +-1 chunk fails."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    from families.llama4.config import Llama4Config
    from families.llama4.decoder import add_stage_profiles, define_stage
    from families.llama4.graph import Graph

    torch.manual_seed(11)
    raw = _tiny_config_dict(chunk_size=4, floor_scale=4)
    raw["text_config"]["num_hidden_layers"] = 2
    raw["text_config"]["no_rope_layers"] = [1, 0]
    raw["text_config"]["moe_layers"] = []  # dense layers for continuous per-row comparison
    raw["text_config"]["intermediate_size_mlp"] = 16

    hf_cfg = transformers.Llama4Config(**raw)
    hf_model = (
        transformers.Llama4ForConditionalGeneration(hf_cfg)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    weights = _weights_from_hf(hf_model)

    # Compare against FP32 evaluation of the exact same BF16 weights.
    hf_fp32 = (
        transformers.Llama4ForConditionalGeneration(hf_cfg)
        .to(device="cuda", dtype=torch.float32)
        .eval()
    )
    hf_fp32.load_state_dict({k: v.float() for k, v in hf_model.state_dict().items()})

    # Prefill 4 tokens [0..3] (chunk 0) then decode across the chunk boundary at pos=4 (chunk 1) and pos=5.
    prompt_ids = torch.tensor([[256, 3, 7, 11]], device="cuda", dtype=torch.long)
    dec_ids = [
        torch.tensor([[15]], device="cuda", dtype=torch.long),
        torch.tensor([[19]], device="cuda", dtype=torch.long),
    ]
    with torch.inference_mode():
        embeds_bf16 = hf_model.get_input_embeddings()(prompt_ids)
        dec_bf16 = [hf_model.get_input_embeddings()(d) for d in dec_ids]
        all_emb = torch.cat([embeds_bf16, *dec_bf16], dim=1).float()
        hf_l0_all = hf_fp32.language_model.model.layers[0](
            all_emb,
            attention_mask=transformers.masking_utils.create_chunked_causal_mask(
                config=hf_cfg.text_config,
                inputs_embeds=all_emb,
                attention_mask=None,
                cache_position=torch.arange(6, device="cuda"),
                past_key_values=None,
                position_ids=torch.arange(6, device="cuda").unsqueeze(0),
            ),
            position_embeddings=hf_fp32.language_model.model.rotary_emb(
                all_emb, torch.arange(6, device="cuda").unsqueeze(0)
            ),
            cache_position=torch.arange(6, device="cuda"),
        )[0]  # [6, 32]

    def run_for_chunk(test_chunk: int) -> tuple[float, float]:
        r2 = _tiny_config_dict(chunk_size=test_chunk, floor_scale=4)
        r2["text_config"]["num_hidden_layers"] = 2
        r2["text_config"]["no_rope_layers"] = [1, 0]
        r2["text_config"]["moe_layers"] = []
        r2["text_config"]["intermediate_size_mlp"] = 16
        c2 = Llama4Config.from_dict(r2)
        capacity = 16

        def _def(net):
            g = Graph(net, weights)
            define_stage(g, c2.text, 0, 1, capacity)
            return g

        plan = _build_plan_bytes(_def, lambda b, o: add_stage_profiles(b, o, c2.text, capacity))
        kv_k = torch.full((1, 2, capacity, 8), float("inf"), device="cuda", dtype=torch.bfloat16)
        kv_v = torch.full((1, 2, capacity, 8), float("inf"), device="cuda", dtype=torch.bfloat16)
        pre_out = _run_trt_plan(
            plan,
            {
                "hidden": embeds_bf16[0],
                "position_id": torch.arange(4, device="cuda", dtype=torch.int32),
                "cache_write_indices": torch.tensor([0], device="cuda", dtype=torch.int32),
                "key_value_lengths": torch.tensor([4], device="cuda", dtype=torch.int32),
                "key_positions": torch.arange(8, device="cuda", dtype=torch.int32),
                "cache_k_0": kv_k,
                "cache_v_0": kv_v,
            },
            profile_idx=0,
        )
        assert pre_out["next_hidden"].shape == (4, 32)
        assert torch.isfinite(pre_out["next_hidden"]).all()
        cur_k, cur_v = pre_out["present_k_0"], pre_out["present_v_0"]
        dec_rows = []
        for pos, d_emb in ((4, dec_bf16[0]), (5, dec_bf16[1])):
            d_out = _run_trt_plan(
                plan,
                {
                    "hidden": d_emb[0],
                    "position_id": torch.tensor([pos], device="cuda", dtype=torch.int32),
                    "cache_write_indices": torch.tensor([pos], device="cuda", dtype=torch.int32),
                    "key_value_lengths": torch.tensor([pos + 1], device="cuda", dtype=torch.int32),
                    "key_positions": torch.arange(8, device="cuda", dtype=torch.int32),
                    "cache_k_0": cur_k,
                    "cache_v_0": cur_v,
                },
                profile_idx=1,
            )
            assert d_out["next_hidden"].shape == (1, 32)
            assert torch.isfinite(d_out["next_hidden"]).all()
            dec_rows.append(d_out["next_hidden"].float())
            cur_k, cur_v = d_out["present_k_0"], d_out["present_v_0"]
        pre_err = (pre_out["next_hidden"].float() - hf_l0_all[:4]).abs().max().item()
        dec_err = (torch.cat(dec_rows, dim=0) - hf_l0_all[4:6]).abs().max().item()
        return pre_err, dec_err

    pre_ok, dec_ok = run_for_chunk(4)
    assert pre_ok < 0.005 and dec_ok < 0.005, f"Healthy chunk=4 error too large: {pre_ok}, {dec_ok}"
    pre_m1, dec_m1 = run_for_chunk(3)
    pre_p1, dec_p1 = run_for_chunk(5)
    healthy = max(pre_ok, dec_ok, 1e-4)
    assert max(pre_m1, dec_m1) > max(0.015, 5.0 * healthy), (
        f"chunk-1 negative control did not separate: {pre_m1}, {dec_m1} vs {healthy}"
    )
    assert max(pre_p1, dec_p1) > max(0.015, 5.0 * healthy), (
        f"chunk+1 negative control did not separate: {pre_p1}, {dec_p1} vs {healthy}"
    )
