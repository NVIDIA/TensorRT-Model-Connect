# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLAP text engine at a tiny config: the fp16 build tracks the fp32 build."""

from __future__ import annotations

import json

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import model  # noqa: E402

WIDTH, LAYERS, HEADS, FFN, VOCAB, LENGTH, PROJ, PAD = 64, 2, 4, 128, 60, 12, 32, 1


def tiny_config() -> dict:
    """A tiny text config with the fields the builder and the scale key read."""
    return {
        "hidden_size": WIDTH,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "intermediate_size": FFN,
        "vocab_size": VOCAB,
        "projection_dim": PROJ,
        "layer_norm_eps": 1e-12,
        "pad_token_id": PAD,
    }


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights for every tensor the engine reads."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix):
        return {f"{prefix}.weight": np.ones(WIDTH, np.float32), f"{prefix}.bias": normal(WIDTH)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    prefix = "text_model.embeddings"
    weights = {
        f"{prefix}.word_embeddings.weight": normal(VOCAB, WIDTH),
        f"{prefix}.token_type_embeddings.weight": normal(1, WIDTH),
        f"{prefix}.position_embeddings.weight": normal(LENGTH + PAD + 1, WIDTH),
    }
    weights.update(norm(f"{prefix}.LayerNorm"))
    for layer in range(LAYERS):
        base = f"text_model.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            weights.update(linear(f"{base}.attention.self.{name}", WIDTH, WIDTH))
        weights.update(linear(f"{base}.attention.output.dense", WIDTH, WIDTH))
        weights.update(norm(f"{base}.attention.output.LayerNorm"))
        weights.update(linear(f"{base}.intermediate.dense", FFN, WIDTH))
        weights.update(linear(f"{base}.output.dense", WIDTH, FFN))
        weights.update(norm(f"{base}.output.LayerNorm"))
    weights.update(linear("text_model.pooler.dense", WIDTH, WIDTH))
    weights.update(linear("text_projection.linear1", PROJ, WIDTH))
    weights.update(linear("text_projection.linear2", PROJ, PROJ))
    return weights


class Engine:
    """A deserialized plan that can be run on CUDA tensors."""

    def __init__(self, plan: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def run(self, torch, inputs: dict, output: str = "embedding"):
        out = torch.empty(tuple(self.engine.get_tensor_shape(output)), device="cuda")
        for name, value in inputs.items():
            self.context.set_tensor_address(name, value.data_ptr())
        self.context.set_tensor_address(output, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out.reshape(-1)

    def layer_kinds(self) -> list[str]:
        inspector = self.engine.create_engine_inspector()
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        return [json.dumps(layer) for layer in info["Layers"]]


def tiny_inputs(torch) -> dict:
    """Token ids with right padding, the mask and RoBERTa position ids."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(
        PAD + 1, VOCAB, (LENGTH,), dtype=torch.int32, device="cuda", generator=generator
    )
    valid = torch.ones(LENGTH, dtype=torch.int32, device="cuda")
    valid[LENGTH - 4 :] = 0
    ids = torch.where(valid.bool(), ids, torch.full_like(ids, PAD))
    positions = (torch.cumsum(valid, 0) * valid + PAD).to(torch.int32)
    return {"input_ids": ids, "attention_mask": valid, "position_ids": positions}


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_fp32() -> None:
    """The fp16 build (the default) gives the fp32 embedding closely and is finite."""
    torch = pytest.importorskip("torch")
    cfg, weights = tiny_config(), tiny_weights()
    inputs = tiny_inputs(torch)
    expected = Engine(model.build_engine(weights, cfg, LENGTH, precision="fp32")).run(torch, inputs)
    got = Engine(model.build_engine(weights, cfg, LENGTH, precision="fp16")).run(torch, inputs)
    assert torch.isfinite(got).all()
    assert torch.nn.functional.cosine_similarity(expected, got, dim=0).item() > 0.999
