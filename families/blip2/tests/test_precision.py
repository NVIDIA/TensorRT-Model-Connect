# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BLIP-2 work precision: fp16 (the default) tracks fp32 at a tiny model config."""

from __future__ import annotations

import numpy as np
import pytest

LENGTH = 12


def tiny_model(seed: int = 0):
    """Random float32 weights and a config dict for every tensor the two engines read."""
    rng = np.random.default_rng(seed)
    width, image, patch, vision_layers = 32, 8, 4, 2
    query, queries, inner, qformer_layers = 32, 4, 64, 2
    text, ffn, vocab, text_layers = 32, 64, 50, 2
    config = dict(
        num_query_tokens=queries,
        vision_config=dict(
            hidden_size=width,
            image_size=image,
            patch_size=patch,
            num_hidden_layers=vision_layers,
            num_attention_heads=4,
            layer_norm_eps=1e-6,
        ),
        qformer_config=dict(
            hidden_size=query,
            num_hidden_layers=qformer_layers,
            num_attention_heads=4,
            layer_norm_eps=1e-12,
            cross_attention_frequency=2,
        ),
        text_config=dict(
            hidden_size=text,
            num_hidden_layers=text_layers,
            num_attention_heads=4,
            ffn_dim=ffn,
            vocab_size=vocab,
        ),
    )
    weights = {}

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm(name, size):
        weights[name + ".weight"] = (1 + normal(size)).astype(np.float32)
        weights[name + ".bias"] = normal(size)

    def linear(name, out, inp):
        weights[name + ".weight"] = normal(out, inp, scale=inp**-0.5)
        weights[name + ".bias"] = normal(out)

    tokens = (image // patch) ** 2 + 1
    weights["vision_model.embeddings.patch_embedding.weight"] = normal(width, 3, patch, patch)
    weights["vision_model.embeddings.patch_embedding.bias"] = normal(width)
    weights["vision_model.embeddings.class_embedding"] = normal(1, 1, width, scale=1)
    weights["vision_model.embeddings.position_embedding"] = normal(1, tokens, width, scale=1)
    for index in range(vision_layers):
        prefix = f"vision_model.encoder.layers.{index}"
        norm(prefix + ".layer_norm1", width)
        norm(prefix + ".layer_norm2", width)
        linear(prefix + ".self_attn.qkv", 3 * width, width)
        linear(prefix + ".self_attn.projection", width, width)
        linear(prefix + ".mlp.fc1", 4 * width, width)
        linear(prefix + ".mlp.fc2", width, 4 * width)
    norm("vision_model.post_layernorm", width)
    weights["query_tokens"] = normal(1, queries, query, scale=1)
    norm("qformer.layernorm", query)
    for index in range(qformer_layers):
        prefix = f"qformer.encoder.layer.{index}"
        kinds = ("attention", "crossattention") if index % 2 == 0 else ("attention",)
        for kind in kinds:
            source = width if kind == "crossattention" else query
            linear(f"{prefix}.{kind}.attention.query", query, query)
            linear(f"{prefix}.{kind}.attention.key", query, source)
            linear(f"{prefix}.{kind}.attention.value", query, source)
            linear(f"{prefix}.{kind}.output.dense", query, query)
            norm(f"{prefix}.{kind}.output.LayerNorm", query)
        linear(prefix + ".intermediate_query.dense", inner, query)
        linear(prefix + ".output_query.dense", query, inner)
        norm(prefix + ".output_query.LayerNorm", query)
    linear("language_projection", text, query)
    decoder = "language_model.model.decoder"
    weights[decoder + ".embed_tokens.weight"] = normal(vocab, text, scale=1)
    weights[decoder + ".embed_positions.weight"] = normal(LENGTH + 2, text, scale=0.5)
    for index in range(text_layers):
        prefix = f"{decoder}.layers.{index}"
        norm(prefix + ".self_attn_layer_norm", text)
        norm(prefix + ".final_layer_norm", text)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(f"{prefix}.self_attn.{name}", text, text)
        linear(prefix + ".fc1", ffn, text)
        linear(prefix + ".fc2", text, ffn)
    norm(decoder + ".final_layer_norm", text)
    return weights, config


def run_plan(plan, inputs, outputs):
    """Run a serialized plan on numpy ``inputs``; return the named float32 outputs."""
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    keep = {}
    for name, value in inputs.items():
        keep[name] = torch.from_numpy(np.ascontiguousarray(value)).cuda()
        context.set_tensor_address(name, keep[name].data_ptr())
    result = {}
    for name in outputs:
        shape = tuple(engine.get_tensor_shape(name))
        result[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
        context.set_tensor_address(name, result[name].data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: value.cpu().numpy() for name, value in result.items()}


def decoder_inputs(config, count=7, seed=1):
    """Native-runtime decoder inputs: image rows first, then text ids, then padding."""
    rng = np.random.default_rng(seed)
    text = config["text_config"]
    queries = config["num_query_tokens"]
    ids = np.ones(LENGTH, np.int32)
    ids[:count] = rng.integers(2, text["vocab_size"], count)
    valid = np.zeros(LENGTH, np.int32)
    valid[:count] = 1
    rows = np.zeros((LENGTH, text["hidden_size"]), np.float32)
    rows[:queries] = rng.normal(0, 1, (queries, text["hidden_size"]))
    image_mask = np.zeros((LENGTH, 1), np.float32)
    image_mask[:queries] = 1
    return dict(
        input_ids=ids,
        attention_mask=valid,
        image_rows=rows,
        image_mask=image_mask,
        last_index=np.asarray([count - 1], np.int32),
    )


def _cosine(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_unqualified_precision_fails_before_loading(precision, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.blip2.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "unused.bundle", "blip2", "images_text_to_text", precision
    )
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build(request, object())


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engines_track_fp32():
    """The fp16 vision and decoder engines give the fp32 engines' outputs closely."""
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.blip2.builders import build_decoder, build_vision

    weights, config = tiny_model()
    image = config["vision_config"]["image_size"]
    pixels = np.random.default_rng(2).normal(0, 1, (1, 3, image, image)).astype(np.float32)
    features, logits = {}, {}
    for precision in ("fp32", "fp16"):
        plan = build_vision(weights, config, precision=precision)
        features[precision] = run_plan(plan, {"pixel_values": pixels}, ["image_features"])[
            "image_features"
        ]
        plan = build_decoder(weights, config, LENGTH, precision=precision)
        logits[precision] = run_plan(plan, decoder_inputs(config), ["logits"])["logits"]
    for outputs in (features, logits):
        assert np.isfinite(outputs["fp16"]).all()
        assert _cosine(outputs["fp32"], outputs["fp16"]) > 0.999
    assert logits["fp16"].argmax() == logits["fp32"].argmax()
