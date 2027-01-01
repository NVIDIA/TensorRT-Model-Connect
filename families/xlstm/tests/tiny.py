# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tiny random xLSTM checkpoint and a step runner for engine tests."""

import json


def tiny_config():
    return {
        "model_type": "xlstm",
        "architectures": ["xLSTMForCausalLM"],
        "embedding_dim": 64,
        "head_dim": 32,
        "num_blocks": 2,
        "num_heads": 2,
        "vocab_size": 128,
        "qk_dim_factor": 0.5,
        "v_dim_factor": 1.0,
        "ffn_proj_factor": 2.667,
        "ffn_round_up_to_multiple_of": 64,
        "norm_eps": 1e-6,
        "eps": 1e-6,
        "gate_soft_cap": 15.0,
        "output_logit_soft_cap": 30.0,
        "weight_mode": "single",
        "force_bos_token_insert": True,
        "bos_token_id": 0,
        "eos_token_id": 2,
    }


def write_checkpoint(directory):
    """Write a random FP32 checkpoint with the tiny configuration; return its Config."""
    import numpy as np
    from safetensors.numpy import save_file

    from families.xlstm.config import Config

    data = tiny_config()
    config = Config.from_hf(data)
    rng = np.random.default_rng(7)
    hidden, heads = config.hidden, config.heads
    query, value = heads * config.query_head, heads * config.value_head

    def matrix(rows, columns):
        return (rng.standard_normal((rows, columns)) / np.sqrt(columns)).astype(np.float32)

    def norm(width):
        return (1.0 + 0.1 * rng.standard_normal(width)).astype(np.float32)

    tensors = {
        "backbone.embeddings.weight": rng.standard_normal((config.vocab, hidden)).astype(
            np.float32
        ),
        "backbone.out_norm.weight": norm(hidden),
        "lm_head.weight": matrix(config.vocab, hidden),
    }
    for layer in range(config.layers):
        block = f"backbone.blocks.{layer}"
        mlstm = f"{block}.mlstm_layer"
        tensors |= {
            f"{block}.norm_mlstm.weight": norm(hidden),
            f"{block}.norm_ffn.weight": norm(hidden),
            f"{mlstm}.q.weight": matrix(query, hidden),
            f"{mlstm}.k.weight": matrix(query, hidden),
            f"{mlstm}.v.weight": matrix(value, hidden),
            f"{mlstm}.igate_preact.weight": matrix(heads, hidden),
            f"{mlstm}.igate_preact.bias": rng.standard_normal(heads).astype(np.float32),
            f"{mlstm}.fgate_preact.weight": matrix(heads, hidden),
            f"{mlstm}.fgate_preact.bias": (3.0 + rng.standard_normal(heads)).astype(np.float32),
            f"{mlstm}.ogate_preact.weight": matrix(value, hidden),
            f"{mlstm}.multihead_norm.weight": norm(value),
            f"{mlstm}.out_proj.weight": matrix(hidden, value),
            f"{block}.ffn.proj_up_gate.weight": matrix(config.intermediate, hidden),
            f"{block}.ffn.proj_up.weight": matrix(config.intermediate, hidden),
            f"{block}.ffn.proj_down.weight": matrix(hidden, config.intermediate),
        }
    save_file(tensors, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(data), encoding="utf-8")
    return config


def run_plan(plan, config, ids):
    """Logits of a one-token plan after each of ``ids``, from a zero state."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    token = torch.zeros((1,), dtype=torch.int32, device="cuda")
    logits = torch.empty((1, config.vocab), device="cuda")
    assert context.set_tensor_address("token_id", token.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    banks = [
        (
            f"{kind}_{layer}",
            f"present_{kind}_{layer}",
            [torch.zeros(shape, device="cuda") for _ in range(2)],
        )
        for layer in range(config.layers)
        for kind, shape in zip("cnm", config.state_shapes, strict=True)
    ]
    stream = torch.cuda.Stream()
    rows = []
    for step, value in enumerate(ids):
        token.fill_(value)
        for name, present, pair in banks:
            assert context.set_tensor_address(name, pair[step % 2].data_ptr())
            assert context.set_tensor_address(present, pair[1 - step % 2].data_ptr())
        torch.cuda.synchronize()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(logits[0].clone())
    return torch.stack(rows)
