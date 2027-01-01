# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refuse incompatible encoder graphs before compiling a checkpoint."""

import numpy as np
import pytest

from families.roberta_prelayernorm.model import (
    build_engine,
    checkpoint_vocabulary_id,
    validate_config,
)
from tools.variant_coverage import covers_variant


def configuration():
    return {"model_type": "roberta-prelayernorm",
            "architectures": ["RobertaPreLayerNormForMaskedLM"],
            "hidden_size": 32, "num_attention_heads": 4, "max_position_embeddings": 66}


@pytest.mark.parametrize("key,value", [("hidden_act", "gelu_new"),
    ("position_embedding_type", "relative_key"), ("is_decoder", True),
    ("add_cross_attention", True)])
def test_different_dataflow_is_rejected(key, value):
    with pytest.raises(NotImplementedError):
        validate_config({**configuration(), key: value}, 16)


@pytest.mark.parametrize("length", [0, 1, 65, 512])
def test_profile_cannot_outgrow_position_table(length):
    with pytest.raises(ValueError, match="sequence length"):
        validate_config(configuration(), length)


def test_hidden_geometry_must_match_head_count():
    with pytest.raises(ValueError, match="divisible"):
        validate_config({**configuration(), "num_attention_heads": 3}, 16)



def test_snapshot_vocabulary_and_local_declaration(tmp_path):
    revision = "ab" * 20
    snapshot = tmp_path / "models--publisher--checkpoint" / "snapshots" / revision
    assert checkpoint_vocabulary_id(snapshot, {}) == f"publisher/checkpoint@{revision}"
    assert checkpoint_vocabulary_id(tmp_path, {"vocabulary_id": "local-vocab"}) == "local-vocab"
    with pytest.raises(ValueError, match="pinned Hub snapshot"):
        checkpoint_vocabulary_id(tmp_path, {})


def tiny_checkpoint(seed=0):
    """Random weights of a 2-layer pre-norm encoder with its masked-language-model head."""
    rng = np.random.default_rng(seed)
    width, inner, vocab, positions = 32, 64, 40, 20
    shapes = {
        "roberta_prelayernorm.embeddings.word_embeddings.weight": (vocab, width),
        "roberta_prelayernorm.embeddings.position_embeddings.weight": (positions, width),
        "roberta_prelayernorm.embeddings.token_type_embeddings.weight": (1, width),
        "lm_head.dense.weight": (width, width),
        "lm_head.dense.bias": (width,),
        "lm_head.bias": (vocab,),
    }
    norms = ["roberta_prelayernorm.embeddings.LayerNorm", "roberta_prelayernorm.LayerNorm",
             "lm_head.layer_norm"]
    for layer in range(2):
        prefix = f"roberta_prelayernorm.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            shapes[f"{prefix}.attention.self.{name}.weight"] = (width, width)
            shapes[f"{prefix}.attention.self.{name}.bias"] = (width,)
        shapes[f"{prefix}.attention.output.dense.weight"] = (width, width)
        shapes[f"{prefix}.attention.output.dense.bias"] = (width,)
        shapes[f"{prefix}.intermediate.dense.weight"] = (inner, width)
        shapes[f"{prefix}.intermediate.dense.bias"] = (inner,)
        shapes[f"{prefix}.output.dense.weight"] = (width, inner)
        shapes[f"{prefix}.output.dense.bias"] = (width,)
        norms += [f"{prefix}.attention.LayerNorm", f"{prefix}.intermediate.LayerNorm"]
    weights = {name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
               for name, shape in shapes.items()}
    for name in norms:
        weights[name + ".weight"] = (1 + rng.standard_normal(width) * 0.1).astype(np.float32)
        weights[name + ".bias"] = (rng.standard_normal(width) * 0.1).astype(np.float32)
    config = {**configuration(), "num_hidden_layers": 2, "intermediate_size": inner,
              "vocab_size": vocab, "max_position_embeddings": positions, "pad_token_id": 1}
    return weights, config


def run_plan(plan, ids, mask):
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("logits") == trt.float32
    context = engine.create_execution_context()
    buffers = {"input_ids": torch.tensor(ids, dtype=torch.int32, device="cuda"),
               "attention_mask": torch.tensor(mask, dtype=torch.int32, device="cuda")}
    buffers["logits"] = torch.empty(tuple(engine.get_tensor_shape("logits")), device="cuda")
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["logits"].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
def test_fp16_engine_matches_fp32_engine():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    weights, config = tiny_checkpoint()
    ids, mask = [0, 7, 3, 12, 2, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]
    reference = run_plan(build_engine(weights, config, 8, precision="fp32"), ids, mask)
    half = run_plan(build_engine(weights, config, 8, precision="fp16"), ids, mask)
    assert np.isfinite(half).all()
    rows = slice(0, 5)
    cosine = (reference[rows] * half[rows]).sum(-1) / (
        np.linalg.norm(reference[rows], axis=-1) * np.linalg.norm(half[rows], axis=-1))
    assert cosine.min() > 0.999
    assert (reference[rows].argmax(-1) == half[rows].argmax(-1)).all()


def test_other_precisions_are_refused():
    weights, config = tiny_checkpoint()
    with pytest.raises(ValueError, match="builds"):
        build_engine(weights, config, 8, precision="bf16")
