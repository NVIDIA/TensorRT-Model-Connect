# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TAPAS build options and a tiny engine in both precisions."""

from dataclasses import replace

import pytest

from families.tapas import model as model_mod
from families.tapas.config import TYPE_VOCAB_SIZES, TapasConfig
from tensorrt_model_connect import BuildRequest

HIDDEN, INTER, LAYERS, HEADS, VOCAB, POSITIONS = 64, 128, 2, 4, 16, 32
TINY = TapasConfig(
    vocab_size=VOCAB,
    hidden_size=HIDDEN,
    intermediate_size=INTER,
    num_hidden_layers=LAYERS,
    num_attention_heads=HEADS,
    max_position_embeddings=POSITIONS,
    max_num_rows=8,
    max_num_columns=4,
    layer_norm_eps=1e-12,
    temperature=1.0,
)


def tiny_weights(seed=0):
    """Random float32 weights of every tensor the TAPAS graph reads, as torch tensors."""
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=generator) * 0.05

    weights = {
        "tapas.embeddings.word_embeddings.weight": normal(VOCAB, HIDDEN),
        "tapas.embeddings.position_embeddings.weight": normal(POSITIONS, HIDDEN),
        "tapas.embeddings.LayerNorm.weight": torch.ones(HIDDEN),
        "tapas.embeddings.LayerNorm.bias": torch.zeros(HIDDEN),
        "tapas.pooler.dense.weight": normal(HIDDEN, HIDDEN),
        "tapas.pooler.dense.bias": normal(HIDDEN),
        "aggregation_classifier.weight": normal(4, HIDDEN),
        "aggregation_classifier.bias": normal(4),
        "output_weights": normal(HIDDEN),
        "output_bias": normal(1)[0],
        "column_output_weights": normal(HIDDEN),
        "column_output_bias": normal(1)[0],
    }
    for index, size in enumerate(TYPE_VOCAB_SIZES):
        weights[f"tapas.embeddings.token_type_embeddings_{index}.weight"] = normal(size, HIDDEN)
    shapes = {
        "attention.self.query": (HIDDEN, HIDDEN),
        "attention.self.key": (HIDDEN, HIDDEN),
        "attention.self.value": (HIDDEN, HIDDEN),
        "attention.output.dense": (HIDDEN, HIDDEN),
        "intermediate.dense": (INTER, HIDDEN),
        "output.dense": (HIDDEN, INTER),
    }
    for layer in range(LAYERS):
        prefix = f"tapas.encoder.layer.{layer}."
        for name, shape in shapes.items():
            weights[prefix + name + ".weight"] = normal(*shape)
            weights[prefix + name + ".bias"] = normal(shape[0])
        for norm in ("attention.output.LayerNorm", "output.LayerNorm"):
            weights[prefix + norm + ".weight"] = torch.ones(HIDDEN)
            weights[prefix + norm + ".bias"] = torch.zeros(HIDDEN)
    return weights


def _request(tmp_path, **changes):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "tapas", "context_question_answering", "fp16"
    )
    return replace(request, **changes)


@pytest.mark.parametrize(
    "changes", [{"precision": "bf16"}, {"quantization": "int8"}, {"task": "text_generation"}]
)
def test_unsupported_requests_fail_before_reading_the_checkpoint(tmp_path, changes):
    with pytest.raises(ValueError):
        model_mod.build(_request(tmp_path, **changes), None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp16_engine_keeps_fp32_inputs_and_outputs():
    trt = pytest.importorskip("tensorrt")
    plans = {
        precision: model_mod._build_engine(TINY, tiny_weights(), 16, False, precision)
        for precision in ("fp16", "fp32")
    }
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plans["fp16"])
    for name in ("cell_scores", "column_scores", "aggregation_scores", "attention_bias"):
        assert engine.get_tensor_dtype(name) == trt.float32
