# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.flex_olmo.checkpoint import Config, TOKENIZER_SPLIT, Weights, bytelevel_symbols, read_object, tensor_shapes


@pytest.fixture
def metadata():
    return {
        "architectures": ["FlexOlmoForCausalLM"],
        "model_type": "flex_olmo",
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_experts": 3,
        "num_experts_per_tok": 3,
        "vocab_size": 16,
        "max_position_embeddings": 32,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "rope_theta": 500000,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "tie_word_embeddings": False,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("num_experts_per_tok", 2),
        ("num_key_value_heads", 1),
        ("num_hidden_layers", 1.0),
        ("num_attention_heads", True),
        ("head_dim", 2),
        ("attention_bias", None),
        ("tie_word_embeddings", True),
        ("rope_scaling", {"type": "linear", "factor": 2}),
        ("rope_theta", 1e100),
        ("rms_norm_eps", 1e-50),
        ("eos_token_id", 16),
        ("hidden_act", "gelu"),
    ],
)
def test_rejects_unimplemented_or_invalid_checkpoint_settings(metadata, key, value):
    with pytest.raises(ValueError):
        Config.from_metadata({**metadata, key: value})


def test_tensor_shapes_include_post_norms_and_unpacked_experts(metadata):
    config = Config.from_metadata(metadata)
    expected = tensor_shapes(config)
    layer = "model.layers.0."
    assert layer + "input_layernorm.weight" not in expected
    assert expected[layer + "post_attention_layernorm.weight"] == (8,)
    assert expected[layer + "post_feedforward_layernorm.weight"] == (8,)
    assert expected[layer + "mlp.experts.2.gate_proj.weight"] == (12, 8)
    assert expected[layer + "mlp.experts.2.down_proj.weight"] == (8, 12)
    assert expected[layer + "mlp.gate.weight"] == (3, 8)
    assert config.bos == 0


@pytest.mark.parametrize("defect", ["dtype", "shape", "mapping", "path", "missing"])
def test_checks_safetensors_headers_before_loading_any_weights(metadata, tmp_path, defect):
    config = Config.from_metadata(metadata)
    shapes = tensor_shapes(config)
    target = "model.layers.0.mlp.experts.2.down_proj.weight"
    tensors = {key: np.zeros(shape, np.float32) for key, shape in shapes.items()}
    if defect == "dtype":
        tensors[target] = tensors[target].astype(np.float16)
    elif defect == "shape":
        tensors[target] = tensors[target].T
    elif defect == "missing":
        del tensors[target]
    save_file(tensors, tmp_path / "shard.safetensors")
    mapping = dict.fromkeys(shapes, "shard.safetensors")
    if defect == "mapping":
        del mapping[target]
    elif defect == "path":
        mapping[target] = "../shard.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError):
        with Weights(tmp_path, config):
            pytest.fail("malformed checkpoint passed header validation")


def test_loads_each_tensor_in_native_storage(metadata, tmp_path):
    config = Config.from_metadata(metadata)
    tensors = {
        key: np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        for key, shape in tensor_shapes(config).items()
    }
    save_file(tensors, tmp_path / "model.safetensors")
    with Weights(tmp_path, config) as weights:
        np.testing.assert_array_equal(weights["model.embed_tokens.weight"], tensors["model.embed_tokens.weight"])


def test_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"hidden_size":8,"hidden_size":32}')
    with pytest.raises(ValueError, match="duplicate"):
        read_object(path)


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_native_fp32_builder_rejects_narrowed_precision(precision, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.flex_olmo.model import build

    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "flex_olmo", "text_continuation", precision)
    with pytest.raises(ValueError, match="FP32"):
        build(request, None)


def test_builder_stages_native_weights_one_block_at_a_time(metadata, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from tensorrt_model_connect import BuildRequest, build

    from families.flex_olmo import model

    metadata = dict(metadata, vocab_size=256)
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    tokenizer = {
        "normalizer": None, "post_processor": None, "truncation": None, "padding": None,
        "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": TOKENIZER_SPLIT}, "behavior": "Removed", "invert": True},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ]},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "byte_fallback": False, "ignore_merges": False, "fuse_unk": False,
            "vocab": {symbol: index for index, symbol in enumerate(bytelevel_symbols())}, "merges": [],
        },
        "added_tokens": [],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    cfg = Config.from_metadata(metadata)
    tensors = {
        key: np.full(shape, 258, dtype=np.float32)
        for key, shape in tensor_shapes(cfg).items()
    }
    save_file(tensors, tmp_path / "model.safetensors")
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace())
    seen = []

    def compile_plan(trt, writer, name, config, weights, capacity, verbose, block_index=None):
        seen.append((name, block_index, capacity))
        assert weights["lm_head.weight"].dtype == np.float32
        writer.add_bytes(name, b"plan")

    monkeypatch.setattr(model, "_build_plan", compile_plan)
    destination = tmp_path / "out.bundle"
    build(BuildRequest(tmp_path, destination, "flex_olmo", "text_continuation", "fp32"))
    assert destination.is_file()
    assert seen == [("block_0.plan", 0, 32), ("head.plan", None, 32)]


@pytest.mark.parametrize("document", [b"{}", b'{"model":{}}', b'{"normalizer":null}\x00'])
def test_bad_tokenizer_fails_before_compiling_any_engines(metadata, tmp_path, document):
    from tensorrt_model_connect import BuildRequest

    from families.flex_olmo.model import build

    (tmp_path / "config.json").write_text(json.dumps(metadata))
    (tmp_path / "tokenizer.json").write_bytes(document)
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "flex_olmo", "text_continuation", "fp32")
    with pytest.raises(ValueError, match="FlexOlmo tokenizer"):
        build(request, None)


@pytest.mark.parametrize(
    ("key", "field", "expected"),
    [
        ("num_key_value_heads", "heads", 2),
        ("rms_norm_eps", "epsilon", 1e-6),
        ("rope_theta", "theta", 500000),
    ],
)
def test_missing_metadata_uses_reference_defaults(metadata, key, field, expected):
    del metadata[key]
    assert getattr(Config.from_metadata(metadata), field) == expected


def test_missing_activation_uses_reference_silu_default(metadata):
    assert "hidden_act" not in metadata
    assert Config.from_metadata(metadata) == Config.from_metadata(dict(metadata, hidden_act="silu"))
