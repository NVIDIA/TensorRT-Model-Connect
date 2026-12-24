# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny GLM-4.1V engines in every build variant against the FP32 Transformers model."""

import pytest

from tools.variant_coverage import covers_variant


@pytest.fixture(scope="module")
def tiny():
    import torch
    from transformers import Glm4vConfig, Glm4vForConditionalGeneration

    torch.manual_seed(325)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Glm4vConfig(
        image_start_token_id=60,
        image_end_token_id=62,
        image_token_id=61,
        video_start_token_id=63,
        video_end_token_id=64,
        video_token_id=65,
        text_config=dict(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=96,
            max_position_embeddings=128,
            eos_token_id=2,
            pad_token_id=0,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000.0,
                partial_rotary_factor=0.5,
                mrope_section=[1, 1, 2],
            ),
        ),
        vision_config=dict(
            hidden_size=32,
            out_hidden_size=64,
            intermediate_size=96,
            depth=2,
            num_heads=4,
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            image_size=84,
            attention_bias=False,
        ),
        attn_implementation="eager",
    )
    model = Glm4vForConditionalGeneration(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    model.cuda()
    pixels = torch.randn(16, 1176, device="cuda")
    grid = torch.tensor([[1, 4, 4]], device="cuda")
    count, start = 19, 5
    ids = torch.arange(count, device="cuda")[None] + 3
    ids[:, start - 1] = 60
    ids[:, start : start + 4] = 61
    ids[:, start + 4] = 62
    types = torch.zeros_like(ids)
    types[:, start : start + 4] = 1
    inputs = {}
    projections = {}

    def record(name):
        def hook(_module, args):
            value = float(args[0].abs().max())
            projections[name] = max(projections.get(name, 0.0), value)

        return hook

    for i, layer in enumerate(model.model.language_model.layers):
        for stem, module in (
            ("w_q", layer.self_attn.q_proj),
            ("w_k", layer.self_attn.k_proj),
            ("w_v", layer.self_attn.v_proj),
            ("w_o", layer.self_attn.o_proj),
            ("w_gate_up", layer.mlp.gate_up_proj),
            ("w_down", layer.mlp.down_proj),
        ):
            module.register_forward_pre_hook(record(f"layer.{i}.{stem}"))
    with torch.inference_mode():
        features = model.model.visual(pixels, grid_thw=grid).pooler_output
        positions, _ = model.model.get_rope_index(ids, types, image_grid_thw=grid)
        embeds = model.model.language_model.embed_tokens(ids)
        embeds[:, start : start + 4] = features
        hidden = model.model.language_model(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
        ).last_hidden_state
        logits = model.lm_head(hidden[:, -1:]).cpu()
    padded = torch.zeros(1, 32, dtype=torch.int32)
    padded[:, :count] = ids.cpu().to(torch.int32)
    padded_positions = torch.zeros(3, 32, dtype=torch.int32)
    padded_positions[:, :count] = positions[:, 0].cpu().to(torch.int32)
    indices = torch.zeros(1, 32, dtype=torch.int32)
    indices[:, start : start + 4] = torch.arange(4, dtype=torch.int32)
    inputs = {
        "input_ids": padded,
        "image_indices": indices,
        "position_ids": padded_positions,
        "last_index": torch.tensor([count - 1], dtype=torch.int32),
    }
    return dict(
        config=config.to_dict(),
        weights=weights,
        pixels=pixels.cpu(),
        features=features[None].cpu(),
        inputs=inputs,
        logits=logits,
        amax=projections,
    )


def run_variant(tiny, precision, **options):
    """Image features, last-row logits and text plan of tiny engines; the text engine reads
    the vision engine's features."""
    from families.glm4v.model import compile_engine
    from families.glm4v.tests.trt_check import Plan

    def plan(mode):
        return compile_engine(
            tiny["weights"], tiny["config"], 32, 56, mode, precision=precision, **options
        )

    features = Plan(plan("vision"))({"pixel_values": tiny["pixels"]})["image_features"]
    text = plan("text")
    logits = Plan(text)({**tiny["inputs"], "image_features": features})["logits"]
    return features, logits, text


def cosine(a, b):
    a, b = a.reshape(-1).double(), b.reshape(-1).double()
    return float(a @ b / a.norm() / b.norm())


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_tiny_fp32_engines(tiny):
    import torch

    features, logits, _ = run_variant(tiny, "fp32")
    torch.testing.assert_close(features, tiny["features"], atol=5e-5, rtol=5e-5)
    # The text engine reads the engine's image features, so the logits get a looser bound.
    torch.testing.assert_close(logits, tiny["logits"], atol=2e-4, rtol=1e-4)


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_tiny_bf16_engines(tiny):
    import torch

    features, logits, _ = run_variant(tiny, "bf16")
    assert torch.isfinite(logits).all()
    assert cosine(features, tiny["features"]) > 0.999
    assert cosine(logits, tiny["logits"]) > 0.999


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_tiny_fp8_engines(tiny):
    import json

    import tensorrt as trt
    import torch

    from families.glm4v.quantization import FP8_E4M3_MAX, QuantContext

    scales = {name: value / FP8_E4M3_MAX for name, value in tiny["amax"].items()}
    assert len(scales) == 12
    features, logits, plan = run_variant(tiny, "bf16", quant=QuantContext(scales))
    assert torch.isfinite(logits).all()
    assert cosine(features, tiny["features"]) > 0.999
    assert cosine(logits, tiny["logits"]) > 0.99
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    layers = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )["Layers"]
    assert any("fp8" in json.dumps(layer).lower() for layer in layers)
