# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny ERNIE 4.5 MoE checkpoint through the bf16 and fp32 decode engines against transformers."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from .. import model  # noqa: E402

LENGTH = 16


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """A random bf16 checkpoint in the original layout (one tensor per expert projection)."""
    from transformers import Ernie4_5_MoeConfig, Ernie4_5_MoeForCausalLM

    config = Ernie4_5_MoeConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        moe_num_experts=8,
        moe_k=2,
        moe_layer_start_index=1,
        moe_layer_interval=1,
        moe_num_shared_experts=1,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        initializer_range=0.1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    reference = Ernie4_5_MoeForCausalLM(config).eval()
    with torch.no_grad():
        for layer in reference.model.layers[1:]:
            layer.mlp.gate.moe_statics.e_score_correction_bias.normal_(0.0, 0.05)
    directory = tmp_path_factory.mktemp("ernie4_5_moe_tiny")
    reference.to(torch.bfloat16).save_pretrained(directory)
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), "pt") as handle:
        keys = list(handle.keys())
    assert any(".mlp.experts.0.gate_proj.weight" in key for key in keys)
    index = {"weight_map": {key: "model.safetensors" for key in keys}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return directory


def _config(directory: Path) -> dict:
    from transformers import Ernie4_5_MoeConfig

    reference = Ernie4_5_MoeConfig.from_pretrained(directory)
    cfg = reference.to_dict()
    cfg["num_experts"] = reference.num_experts
    cfg["num_experts_per_tok"] = reference.num_experts_per_tok
    cfg["head_dim"] = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    cfg["_sparse_layers"] = [
        i
        for i in range(cfg["num_hidden_layers"])
        if (i + 1) % cfg["moe_layer_interval"] == 0
        and cfg["moe_layer_start_index"] <= i <= cfg["moe_layer_end_index"]
    ]
    assert cfg["_sparse_layers"] == [1, 2]
    return cfg


def _decode(plan: bytes, cfg: dict, tokens: list[int]) -> torch.Tensor:
    """Run the engine one token at a time with the KV copies of the native runtime."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    shape = (1, cfg["num_key_value_heads"], LENGTH, cfg["head_dim"])
    pairs, binds = [], {}
    for layer in range(cfg["num_hidden_layers"]):
        for name in ("k", "v"):
            cache, present = torch.zeros(shape, device="cuda"), torch.zeros(shape, device="cuda")
            binds[f"cache_{name}_{layer}"], binds[f"present_{name}_{layer}"] = cache, present
            pairs.append((cache, present))
    token = torch.zeros(1, dtype=torch.int32, device="cuda")
    position = torch.zeros(1, dtype=torch.int32, device="cuda")
    logits = torch.zeros(1, cfg["vocab_size"], device="cuda")
    binds.update(input_ids=token, position=position, logits=logits)
    for name, tensor in binds.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    rows = []
    for index, value in enumerate(tokens):
        token.fill_(value)
        position.fill_(index)
        assert context.execute_async_v3(stream.cuda_stream)
        for cache, present in pairs:
            cache.copy_(present)
        rows.append(logits.clone())
    stream.synchronize()
    return torch.cat(rows).cpu()


def _plan(directory: Path, cfg: dict, precision: str) -> bytes:
    stream = io.BytesIO()
    weights = model.load_weights(directory, cfg, precision)
    model.build_engine(weights, cfg, LENGTH, stream, precision=precision)
    return stream.getvalue()


def test_bf16_weights_keep_the_checkpoint_bits(checkpoint):
    cfg = _config(checkpoint)
    fp32 = model.load_weights(checkpoint, cfg, "fp32")
    bf16 = model.load_weights(checkpoint, cfg, "bf16")
    assert fp32.keys() == bf16.keys()
    sixteen = {key for key, value in bf16.items() if value.dtype == np.uint16}
    assert "model.layers.1.mlp.experts.gate_up" in sixteen
    assert "model.layers.2.mlp.experts.down" in sixteen
    assert "model.layers.0.mlp.down_proj.weight" in sixteen
    assert "model.layers.1.mlp.shared_experts.up_proj.weight" in sixteen
    assert "model.layers.1.self_attn.o_proj.weight" in sixteen
    assert "model.embed_tokens.weight" in sixteen
    assert bf16["lm_head.weight"] is bf16["model.embed_tokens.weight"]
    assert "model.layers.1.mlp.gate.weight" not in sixteen
    assert "model.layers.1.mlp.moe_statics.e_score_correction_bias" not in sixteen
    assert "model.norm.weight" not in sixteen
    for key in sixteen:
        restored = (bf16[key].astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(restored, fp32[key])
    with pytest.raises(ValueError, match="precision"):
        model.load_weights(checkpoint, cfg, "fp16")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tiny_engine_matches_transformers(checkpoint, precision):
    if not torch.cuda.is_available():
        pytest.skip("the engine test needs a CUDA GPU")
    from transformers import AutoModelForCausalLM

    cfg = _config(checkpoint)
    tokens = np.random.default_rng(1).integers(0, cfg["vocab_size"], LENGTH).tolist()
    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        expected = reference(input_ids=torch.tensor([tokens])).logits[0].float()
    logits = _decode(_plan(checkpoint, cfg, precision), cfg, tokens)
    assert torch.isfinite(logits).all()
    assert (logits.argmax(-1) == expected.argmax(-1)).float().mean() >= 0.9
    cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=-1)
    error = (logits - expected).abs().max() / expected.abs().max()
    if precision == "fp32":
        assert float(cosine.min()) > 0.99999 and float(error) < 1e-3
    else:
        # bf16 rounding can flip a near-tie expert choice on a few tokens of this random model.
        assert float(cosine.mean()) > 0.995 and float(cosine.median()) > 0.999
