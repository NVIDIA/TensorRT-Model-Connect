# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny LFM2 MoE checkpoint through the bf16 and fp32 decode engines against transformers."""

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
    """A random bf16 checkpoint in the original layout (one w1/w2/w3 tensor per expert)."""
    from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

    config = Lfm2MoeConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        num_dense_layers=1,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        initializer_range=0.1,
    )
    torch.manual_seed(0)
    reference = Lfm2MoeForCausalLM(config).eval()
    with torch.no_grad():
        for layer in reference.model.layers[config.num_dense_layers :]:
            layer.feed_forward.expert_bias.normal_(0.0, 0.05)
    directory = tmp_path_factory.mktemp("lfm2_moe_tiny")
    reference.to(torch.bfloat16).save_pretrained(directory)
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), "pt") as handle:
        keys = list(handle.keys())
    assert any(".experts.0.w1.weight" in key for key in keys)
    index = {"weight_map": {key: "model.safetensors" for key in keys}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return directory


def _config(directory: Path) -> dict:
    from transformers import Lfm2MoeConfig

    cfg = Lfm2MoeConfig.from_pretrained(directory).to_dict()
    cfg["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
    return cfg


def _decode(plan: bytes, cfg: dict, tokens: list[int]) -> torch.Tensor:
    """Run the engine one token at a time with the state copies of the native runtime."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    kv, dim, width = cfg["num_key_value_heads"], cfg["head_dim"], cfg["hidden_size"]
    pairs, binds = [], {}
    for layer, kind in enumerate(cfg["layer_types"]):
        if kind == "conv":
            names = [("conv", (1, width, cfg["conv_L_cache"] - 1))]
        else:
            names = [("k", (1, kv, LENGTH, dim)), ("v", (1, kv, LENGTH, dim))]
        for name, shape in names:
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
    assert "model.layers.1.feed_forward.experts.gate_up" in sixteen
    assert "model.layers.0.feed_forward.w2.weight" in sixteen
    assert "model.embed_tokens.weight" in sixteen
    assert "model.layers.1.feed_forward.gate.weight" not in sixteen
    assert "model.layers.0.conv.conv.weight" not in sixteen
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
