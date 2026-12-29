# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tiny ERNIE 4.5 checkpoint through the bf16 and fp32 decode engines against transformers."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from families.ernie4_5 import model  # noqa: E402
from tools.variant_coverage import covers_variant  # noqa: E402

LENGTH = 16
# Reference top-2 gap, as a fraction of the largest logit, above which top-1 must agree.
NEAR_TIE = 0.04


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """A random bf16 checkpoint with a tied head, saved like the published one."""
    from transformers import Ernie4_5Config, Ernie4_5ForCausalLM

    config = Ernie4_5Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=96,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        initializer_range=0.1,
        rope_theta=500000.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    reference = Ernie4_5ForCausalLM(config).eval()
    directory = tmp_path_factory.mktemp("ernie4_5_tiny")
    reference.to(torch.bfloat16).save_pretrained(directory)
    path = directory / "config.json"
    saved = json.loads(path.read_text())
    # The family reads the flat config keys of the published checkpoint.
    saved.setdefault("rope_theta", 500000.0)
    saved.setdefault("use_bias", False)
    path.write_text(json.dumps(saved))
    return directory


def config(directory: Path) -> dict:
    return json.loads((directory / "config.json").read_text())


def decode(plan: bytes, cfg: dict, tokens: list[int]) -> torch.Tensor:
    """Run the engine one token at a time with the KV copies of the native runtime."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    width = cfg["num_key_value_heads"] * cfg["head_dim"]
    pairs, binds = [], {}
    for layer in range(cfg["num_hidden_layers"]):
        for name in ("k", "v"):
            past, present = (
                torch.zeros(LENGTH, width, device="cuda"),
                torch.zeros(LENGTH, width, device="cuda"),
            )
            binds[f"past_{name}_{layer}"], binds[f"present_{name}_{layer}"] = past, present
            pairs.append((past, present))
    token = torch.zeros(1, dtype=torch.int32, device="cuda")
    position = torch.zeros(1, dtype=torch.int32, device="cuda")
    logits = torch.zeros(1, cfg["vocab_size"], device="cuda")
    binds.update(input_ids=token, position=position, logits=logits)
    for name, tensor in binds.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    rows = []
    for index, value in enumerate(tokens):
        token.fill_(value)
        position.fill_(index)
        assert context.execute_async_v3(stream.cuda_stream)
        for past, present in pairs:
            past.copy_(present)
        rows.append(logits.clone())
    stream.synchronize()
    return torch.cat(rows).cpu()


def test_bf16_weights_keep_the_checkpoint_bits(checkpoint):
    cfg = config(checkpoint)
    fp32 = model.load_weights(checkpoint, cfg, "fp32")
    bf16 = model.load_weights(checkpoint, cfg, "bf16")
    assert fp32.keys() == bf16.keys()
    sixteen = {name for name, value in bf16.items() if value.dtype == ml_dtypes.bfloat16}
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert f"model.layers.1.self_attn.{name}.weight" in sixteen
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert f"model.layers.0.mlp.{name}.weight" in sixteen
    assert "model.embed_tokens.weight" in sixteen
    assert bf16["lm_head.weight"] is bf16["model.embed_tokens.weight"]
    assert (
        "model.norm.weight" not in sixteen
        and "model.layers.0.input_layernorm.weight" not in sixteen
    )
    for name in sixteen:
        np.testing.assert_array_equal(bf16[name].astype(np.float32), fp32[name])
    with pytest.raises(ValueError, match="precision"):
        model.load_weights(checkpoint, cfg, "fp16")


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_tiny_fp32_engine_matches_transformers(checkpoint):
    _check_tiny_engine(checkpoint, "fp32")


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_tiny_bf16_engine_matches_transformers(checkpoint):
    _check_tiny_engine(checkpoint, "bf16")


def _check_tiny_engine(checkpoint, precision):
    if not torch.cuda.is_available():
        pytest.fail("the engine test needs a CUDA GPU")
    from transformers import AutoModelForCausalLM

    cfg = config(checkpoint)
    tokens = np.random.default_rng(1).integers(0, cfg["vocab_size"], LENGTH).tolist()
    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        expected = reference(input_ids=torch.tensor([tokens])).logits[0].float()
    weights = model.load_weights(checkpoint, cfg, precision)
    logits = decode(model.compile_engine(cfg, weights, LENGTH), cfg, tokens)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=-1)
    error = (logits - expected).abs().max() / expected.abs().max()
    if precision == "fp32":
        assert float(cosine.min()) > 0.99999 and float(error) < 1e-3
    else:
        assert float(cosine.min()) > 0.999 and float(error) < 0.05
    # Top-1 must agree wherever the reference top-2 gap is clear of rounding. In bf16 the
    # largest row error is 0.014 to 0.017 of the largest logit (B200, B300; seeds 0 to 3),
    # so two logits move apart by at most about 0.035: a gap above NEAR_TIE keeps its order.
    # The random tiny model has near-ties (gaps of 0.0007 and 0.0014 for these tokens) whose
    # order bf16 rounding can flip on any GPU; 11 of the 16 positions are clear.
    top2 = expected.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) / expected.abs().max() > NEAR_TIE
    assert int(clear.sum()) >= 11
    assert bool((logits.argmax(-1) == expected.argmax(-1))[clear].all())
