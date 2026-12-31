# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.yoso.model import build, build_engine, resolve
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _config(root):
    cfg = {
        "model_type": "yoso",
        "architectures": ["YosoForMaskedLM"],
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "vocab_size": 16,
        "max_position_embeddings": 4096,
        "type_vocab_size": 1,
        "layer_norm_eps": 1e-12,
        "use_expectation": True,
        "hash_code_len": 9,
        "conv_window": None,
    }
    vocabulary = {f"token-{index}": index for index in range(15)} | {"<mask>": 15}
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocabulary}}))
    (root / "special_tokens_map.json").write_text(json.dumps({"mask_token": {"content": "<mask>"}}))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"name_or_path": "fixture-yoso-vocabulary"})
    )
    return cfg


def test_mask_metadata_and_long_position_capacity_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["mask_index"] == 15
    assert cfg["vocabulary_id"] == "fixture-yoso-vocabulary"
    assert cfg["max_sequence_length"] == 64
    assert cfg["hash_code_len"] == 9
    assert resolve(tmp_path, 4096)["max_sequence_length"] == 4096


def test_missing_mask_and_duplicate_vocabulary_ids_fail(tmp_path):
    _config(tmp_path)
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"mask_token": "missing"}))
    with pytest.raises(ValueError, match="mask token"):
        resolve(tmp_path)
    _config(tmp_path)
    tokenizer = json.loads((tmp_path / "tokenizer.json").read_text())
    tokenizer["model"]["vocab"]["token-0"] = 1
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    with pytest.raises(ValueError, match="vocabulary"):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 4097, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"use_expectation": False},
        {"conv_window": 3},
        {"hash_code_len": 0},
        {"hidden_act": "gelu_new"},
        {"layer_norm_eps": 0},
        {"num_attention_heads": 5},
    ],
)
def test_unsupported_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"precision": "fp16", "quantization": "fp8"},
        {"backend": "trt_rtx"},
        {"task": "text_to_token_features"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "yoso", "masked_text_to_token_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def tiny_checkpoint(seed=0):
    """Random weights of a 2-layer YOSO masked-language model."""
    rng = np.random.default_rng(seed)
    width, inner, vocab, positions = 32, 64, 40, 20
    shapes = {
        "yoso.embeddings.word_embeddings.weight": (vocab, width),
        "yoso.embeddings.position_embeddings.weight": (positions + 2, width),
        "yoso.embeddings.token_type_embeddings.weight": (1, width),
        "cls.predictions.transform.dense.weight": (width, width),
        "cls.predictions.transform.dense.bias": (width,),
        "cls.predictions.decoder.weight": (vocab, width),
        "cls.predictions.decoder.bias": (vocab,),
    }
    norms = ["yoso.embeddings.LayerNorm", "cls.predictions.transform.LayerNorm"]
    for layer in range(2):
        prefix = f"yoso.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            shapes[f"{prefix}.attention.self.{name}.weight"] = (width, width)
            shapes[f"{prefix}.attention.self.{name}.bias"] = (width,)
        shapes[f"{prefix}.attention.output.dense.weight"] = (width, width)
        shapes[f"{prefix}.attention.output.dense.bias"] = (width,)
        shapes[f"{prefix}.intermediate.dense.weight"] = (inner, width)
        shapes[f"{prefix}.intermediate.dense.bias"] = (inner,)
        shapes[f"{prefix}.output.dense.weight"] = (width, inner)
        shapes[f"{prefix}.output.dense.bias"] = (width,)
        norms += [f"{prefix}.attention.output.LayerNorm", f"{prefix}.output.LayerNorm"]
    weights = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in shapes.items()
    }
    for name in norms:
        weights[name + ".weight"] = (1 + rng.standard_normal(width) * 0.1).astype(np.float32)
        weights[name + ".bias"] = (rng.standard_normal(width) * 0.1).astype(np.float32)
    config = {
        "hidden_size": width,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "intermediate_size": inner,
        "vocab_size": vocab,
        "max_position_embeddings": positions,
        "type_vocab_size": 1,
        "layer_norm_eps": 1e-12,
        "hash_code_len": 9,
        "max_sequence_length": 16,
    }
    return weights, config


def run_plan(plan, ids):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tokens = torch.tensor([ids], dtype=torch.int32, device="cuda")
    positions = torch.arange(2, len(ids) + 2, dtype=torch.int32, device="cuda")[None]
    logits = torch.empty((1, len(ids), 40), dtype=torch.float32, device="cuda")
    for name, tensor in (("input_ids", tokens), ("position_ids", positions)):
        context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits[0].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_engine_matches_fp32_engine():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    weights, config = tiny_checkpoint()
    ids = [0, 7, 3, 12, 39, 5, 5, 21, 2]
    reference = run_plan(build_engine(weights, config, precision="fp32"), ids)
    half = run_plan(build_engine(weights, config, precision="fp16"), ids)
    assert np.isfinite(half).all()
    cosine = (reference * half).sum(-1) / (
        np.linalg.norm(reference, axis=-1) * np.linalg.norm(half, axis=-1)
    )
    assert cosine.min() > 0.999
    assert (reference.argmax(-1) == half.argmax(-1)).all()


def test_other_engine_precisions_are_refused():
    weights, config = tiny_checkpoint()
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine(weights, config, precision="bf16")
