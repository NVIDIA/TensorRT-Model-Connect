# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny Emu3 text engines in every build variant against the FP32 Transformers model."""

import pytest

from tools.variant_coverage import covers_variant

CAPACITY = 24


@pytest.fixture(scope="module")
def tiny():
    import torch
    from transformers import Emu3Config, Emu3ForConditionalGeneration

    torch.manual_seed(409)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Emu3Config(
        text_config=dict(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=97,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            max_position_embeddings=64,
        ),
        vq_config=dict(base_channels=32, hidden_size=128, codebook_size=17, num_res_blocks=2),
        vocabulary_map={
            "<image>": 3,
            "<|extra_200|>": 4,
            **{f"<|visual token {i:06d}|>": 5 + i for i in range(17)},
        },
    )
    model = Emu3ForConditionalGeneration(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    amax = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].abs().max()))

        return hook

    for i, layer in enumerate(model.model.text_model.layers):
        for stem, module in (
            ("w_gate", layer.mlp.gate_proj),
            ("w_up", layer.mlp.up_proj),
            ("w_down", layer.mlp.down_proj),
        ):
            module.register_forward_pre_hook(record(f"layer.{i}.{stem}"))
    ids = torch.randint(0, 97, (1, CAPACITY))
    length = 17
    with torch.inference_mode():
        logits = model(input_ids=ids[:, :length], use_cache=False).logits[:, -1:]
    inputs = {
        "input_ids": ids.to(torch.int32),
        "last_index": torch.tensor([length - 1], dtype=torch.int32),
    }
    return dict(config=config.to_dict(), weights=weights, inputs=inputs, logits=logits, amax=amax)


def run_variant(tiny, precision, **options):
    """Last-row logits and the plan of a tiny text engine."""
    from families.emu3.model import compile_engine
    from families.emu3.tests.trt_check import Plan

    plan = compile_engine(
        tiny["weights"], tiny["config"], "text", capacity=CAPACITY, precision=precision, **options
    )
    return Plan(plan)(tiny["inputs"])["logits"], plan


def cosine(a, b):
    a, b = a.reshape(-1).double(), b.reshape(-1).double()
    return float(a @ b / a.norm() / b.norm())


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_tiny_fp32_text_engine(tiny):
    import torch

    logits, _ = run_variant(tiny, "fp32")
    torch.testing.assert_close(logits, tiny["logits"], atol=5e-5, rtol=5e-5)


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_tiny_bf16_text_engine(tiny):
    import torch

    logits, _ = run_variant(tiny, "bf16")
    assert torch.isfinite(logits).all()
    assert cosine(logits, tiny["logits"]) > 0.999


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_tiny_fp8_text_engine(tiny):
    import json

    import tensorrt as trt
    import torch

    from families.emu3.quantization import FP8_E4M3_MAX, QuantContext

    scales = {name: value / FP8_E4M3_MAX for name, value in tiny["amax"].items()}
    assert len(scales) == 6
    logits, plan = run_variant(tiny, "bf16", quant=QuantContext(scales))
    assert torch.isfinite(logits).all()
    assert cosine(logits, tiny["logits"]) > 0.99
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    layers = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )["Layers"]
    assert any("fp8" in json.dumps(layer).lower() for layer in layers)
