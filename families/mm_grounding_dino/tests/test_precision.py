# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MM Grounding DINO fp16 build (the default): a tiny fp16 text tower tracks fp32."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import config as config_module, text_builder  # noqa: E402
from .test_model import _model_dir  # noqa: E402

WIDTH, LAYERS, HEADS, FFN, VOCAB, LENGTH = 64, 2, 4, 128, 40, 12
TEXT = "model.text_backbone"


def tiny_cfg(tmp_path: Path) -> dict:
    """The resolved config of the minimal checkpoint with a tiny text tower."""
    cfg = config_module.resolve(_model_dir(tmp_path), image_size=800)
    cfg["text"] = {"num_hidden_layers": LAYERS, "num_attention_heads": HEADS}
    return cfg


def tiny_text_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights of a tiny BERT text tower."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix):
        return {f"{prefix}.weight": np.ones(WIDTH, np.float32), f"{prefix}.bias": normal(WIDTH)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    weights = {
        f"{TEXT}.embeddings.word_embeddings.weight": normal(VOCAB, WIDTH),
        f"{TEXT}.embeddings.position_embeddings.weight": normal(LENGTH, WIDTH),
        f"{TEXT}.embeddings.token_type_embeddings.weight": normal(2, WIDTH),
    }
    weights.update(norm(f"{TEXT}.embeddings.LayerNorm"))
    for layer in range(LAYERS):
        base = f"{TEXT}.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            weights.update(linear(f"{base}.attention.self.{name}", WIDTH, WIDTH))
        weights.update(linear(f"{base}.attention.output.dense", WIDTH, WIDTH))
        weights.update(norm(f"{base}.attention.output.LayerNorm"))
        weights.update(linear(f"{base}.intermediate.dense", FFN, WIDTH))
        weights.update(linear(f"{base}.output.dense", WIDTH, FFN))
        weights.update(norm(f"{base}.output.LayerNorm"))
    return weights


def run_text_tower(torch, weights, cfg, precision, configure=None, **build_kwargs):
    """Build the text tower at ``precision``, run it once; returns (hidden states, plan)."""
    work, work_trt = (np.float16, trt.float16) if precision == "fp16" else (np.float32, trt.float32)
    rng = np.random.default_rng(3)
    ids = rng.integers(0, VOCAB, LENGTH).astype(np.int32)
    positions = np.arange(LENGTH, dtype=np.int32)
    mask = np.zeros((1, LENGTH, LENGTH), np.float32)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    inputs = [network.add_input(n, trt.int32, (LENGTH,)) for n in ("ids", "types", "positions")]
    mask_in = network.add_input("mask", trt.float32, mask.shape)
    mask_work = network.add_cast(mask_in, work_trt).get_output(0)
    hidden = text_builder.build_text_encoder(
        network, weights, cfg["text"], *inputs, mask_work, dtype=work, **build_kwargs
    )
    out = network.add_cast(hidden, trt.float32).get_output(0)
    out.name = "y"
    network.mark_output(out)
    config = builder.create_builder_config()
    if configure is not None:
        configure(config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    context = trt.Runtime(logger).deserialize_cuda_engine(plan).create_execution_context()
    feed = {
        "ids": torch.from_numpy(ids).cuda(),
        "types": torch.zeros(LENGTH, dtype=torch.int32).cuda(),
        "positions": torch.from_numpy(positions).cuda(),
        "mask": torch.from_numpy(mask).cuda(),
    }
    y = torch.empty((1, LENGTH, WIDTH), device="cuda")
    for name, value in feed.items():
        context.set_tensor_address(name, value.data_ptr())
    context.set_tensor_address("y", y.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return y.reshape(-1), plan


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_text_tower_tracks_fp32(tmp_path: Path) -> None:
    """The fp16 text tower (norms in fp32) gives the fp32 hidden states closely."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny_text_weights(), tiny_cfg(tmp_path)
    reference, _ = run_text_tower(torch, weights, cfg, "fp32")
    actual, _ = run_text_tower(torch, weights, cfg, "fp16")
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(reference, actual, dim=0).item() > 0.999
