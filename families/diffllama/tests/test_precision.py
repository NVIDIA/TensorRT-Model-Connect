# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiffLlama fp16 build: a tiny engine against the float32 reference."""

from __future__ import annotations

import json

import pytest


def tiny_error(tmp_path, precision: str, quant_scale: float | None = None) -> float:
    """Largest per-position relative L2 error of a tiny random DiffLlama engine's features."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from transformers import DiffLlamaConfig, DiffLlamaForCausalLM

    from families.diffllama.model import build_engine, resolve

    torch.manual_seed(3)
    raw = dict(
        model_type="diffllama",
        architectures=["DiffLlamaForCausalLM"],
        hidden_act="silu",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=96,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        rope_scaling=dict(
            rope_type="llama3",
            factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=16,
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))
    model = DiffLlamaForCausalLM(DiffLlamaConfig.from_pretrained(tmp_path)).eval()
    cfg = resolve(tmp_path, 32)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    ids = torch.randint(0, 96, (1, 20), generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        expected = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    quant = None
    if quant_scale is not None:
        from families.diffllama.quantization import DiffLlamaQuantContext, projections

        quant = DiffLlamaQuantContext({name: quant_scale for name in projections(cfg)})
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(
        build_engine(weights, cfg, precision=precision, quant=quant)
    )
    context = engine.create_execution_context()
    inputs = dict(
        input_ids=ids.int().cuda(), position_ids=torch.arange(20, dtype=torch.int32).cuda()
    )
    for name, value in inputs.items():
        assert context.set_input_shape(name, tuple(value.shape))
    out = torch.empty(tuple(context.get_tensor_shape("last_hidden_state")), device="cuda")
    for name, value in {**inputs, "last_hidden_state": out}.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    actual = out[0].cpu()
    assert torch.isfinite(actual).all()
    return float(((actual - expected).norm(dim=-1) / expected.norm(dim=-1)).max())


def test_tiny_fp16_engine_follows_the_reference(tmp_path) -> None:
    assert tiny_error(tmp_path, "fp16") <= 0.01
