# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.lilt.checkpoint import load_config, weight_shapes
from families.lilt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


CONFIG = {
    "architectures": ["LiltModel"],
    "model_type": "lilt",
    "hidden_act": "gelu",
    "position_embedding_type": "absolute",
    "type_vocab_size": 1,
    "hidden_size": 768,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "channel_shrink_ratio": 4,
    "intermediate_size": 3072,
    "max_position_embeddings": 514,
    "max_2d_position_embeddings": 1024,
    "vocab_size": 50265,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
    "layer_norm_eps": 1e-5,
}


def test_checkpoint_layout_shape_and_task(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CONFIG))
    config = load_config(path)
    shapes = weight_shapes(config)
    assert shapes["layout_embeddings.box_linear_embeddings.weight"] == (192, 768)
    assert shapes["encoder.layer.11.attention.self.layout_query.weight"] == (192, 192)
    assert shapes["encoder.layer.0.intermediate.dense.weight"] == (3072, 768)
    family, support = resolve_family(ModelMetadata(CONFIG, {}))
    assert family == "lilt"
    assert support.tasks == ("document_words_to_token_features",)
    assert support.default_precision == "fp16"
    owned = describe(ModelMetadata(CONFIG, {}))
    assert owned.default_task == "document_words_to_token_features"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("channel_shrink_ratio", 3),
        ("num_attention_heads", 7),
        ("hidden_size", 768.0),
        ("max_2d_position_embeddings", 1000),
        ("type_vocab_size", True),
        ("layer_norm_eps", 1e-100),
        ("layer_norm_eps", float("inf")),
    ],
)
def test_rejects_invalid_graph_contract(tmp_path, key, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**CONFIG, key: value}))
    with pytest.raises(ValueError):
        load_config(path)


def test_builder_rejects_tokenizer_mismatch_before_starting_tensorrt(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.lilt.model import build

    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "normalizer": None,
                "truncation": None,
                "padding": None,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True},
                "post_processor": {
                    "type": "RobertaProcessing",
                    "add_prefix_space": True,
                    "cls": ["<s>", 0],
                    "sep": ["</s>", 2],
                },
                "model": {
                    "type": "BPE",
                    "dropout": None,
                    "unk_token": None,
                    "continuing_subword_prefix": "",
                    "end_of_word_suffix": "",
                    "fuse_unk": False,
                    "vocab": {"<s>": 0, "<pad>": 1, "</s>": 2},
                },
            }
        )
    )
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="lilt",
        task="document_words_to_token_features",
        precision="fp32",
    )
    with pytest.raises(ValueError, match="vocabulary does not match"):
        build(request, None)


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_builder_rejects_unsupported_precision(tmp_path, precision):
    from tensorrt_model_connect import BuildRequest

    from families.lilt.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "never-built.bundle",
        family="lilt",
        task="document_words_to_token_features",
        precision=precision,
    )
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, None)
