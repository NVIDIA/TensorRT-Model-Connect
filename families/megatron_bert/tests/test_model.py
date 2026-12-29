# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the Megatron-BERT build contract."""

import json
from pathlib import Path

import pytest

from ..model import EncoderConfig


def config_file(path: Path, **overrides) -> Path:
    """Write a minimal valid Megatron-BERT configuration."""
    document = {
        "model_type": "megatron-bert",
        "hidden_act": "gelu",
        "hidden_size": 8,
        "intermediate_size": 16,
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 12,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "type_vocab_size": 2,
        "vocab_size": 32,
    }
    path.joinpath("config.json").write_text(json.dumps(document | overrides), encoding="utf-8")
    return path


def test_config_preserves_encoder_dimensions(tmp_path):
    """The graph dimensions and tiny normalization epsilon come from the checkpoint."""
    config = EncoderConfig.load(config_file(tmp_path))
    assert (config.hidden, config.heads, config.layers, config.intermediate) == (8, 2, 2, 16)
    assert (config.positions, config.vocab, config.epsilon) == (12, 32, 1e-12)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"hidden_size": 7}, "divisible"),
        ({"num_attention_heads": True}, "num_attention_heads"),
        ({"is_decoder": True}, "encoder"),
        ({"is_decoder": None}, "encoder"),
        ({"add_cross_attention": 0}, "encoder"),
        ({"add_cross_attention": True}, "encoder"),
        ({"position_embedding_type": "relative_key"}, "absolute"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"pad_token_id": 32}, "pad_token_id"),
        ({"model_type": "bert"}, "model_type"),
    ],
)
def test_reject_unsupported_checkpoint_contract(tmp_path, override, match):
    """Invalid or different graph configurations fail before TensorRT is imported."""
    with pytest.raises(ValueError, match=match):
        EncoderConfig.load(config_file(tmp_path, **override))


@pytest.mark.parametrize(
    ("override", "error", "match"),
    [
        ({"task": "text_continuation"}, ValueError, "supports encoding"),
        ({"precision": "bf16"}, ValueError, "fp16 or fp32"),
        ({"quantization": "int8"}, NotImplementedError, "fp8 or none"),
        ({"tensor_parallel_size": 2}, ValueError, "parallel"),
        ({"context_parallel_size": 2}, ValueError, "parallel"),
        ({"max_batch_size": 2}, ValueError, "batch"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"max_sequence_length": 13}, ValueError, "checkpoint"),
    ],
)
def test_reject_unsupported_build_before_checkpoint_load(tmp_path, override, error, match):
    """Unsupported requests fail before reading weights or initializing TensorRT."""
    from tensorrt_model_connect import BuildRequest

    from ..model import build

    arguments = {
        "model_dir": config_file(tmp_path),
        "output_path": tmp_path / "encoder.trtmc",
        "family": "megatron_bert",
        "task": "encoding",
        "precision": "fp32",
    }
    with pytest.raises(error, match=match):
        build(BuildRequest(**(arguments | override)), writer=None)


def test_build_does_not_treat_zero_length_as_omitted(tmp_path):
    """Validate an explicitly supplied window at the family entry point."""
    from tensorrt_model_connect import BuildRequest

    from ..model import build

    request = BuildRequest(
        model_dir=config_file(tmp_path),
        output_path=tmp_path / "encoder.trtmc",
        family="megatron_bert",
        task="encoding",
        precision="fp32",
    )
    object.__setattr__(request, "max_sequence_length", 0)
    with pytest.raises(ValueError, match="max_sequence_length"):
        build(request, writer=None)


def test_config_uses_transformers_structural_defaults(tmp_path):
    """A metadata-only Megatron-BERT config inherits upstream dimensions."""
    tmp_path.joinpath("config.json").write_text('{"model_type":"megatron-bert"}', encoding="utf-8")
    config = EncoderConfig.load(tmp_path)
    assert (config.hidden, config.heads, config.layers, config.intermediate) == (1024, 16, 24, 4096)
    assert (config.positions, config.vocab, config.type_vocab) == (512, 29056, 2)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("normalizer", None),
        ("pre_tokenizer", {"type": "Whitespace"}),
        ("added_tokens", [{"id": 2, "content": "new", "special": False}]),
        ("model", {"type": "WordPiece", "vocab": {"[UNK]": 0, "a": 31}}),
        ("model", {"type": "WordPiece", "vocab": {"[UNK]": 0, "a": 0}}),
    ],
)
def test_rejects_unsupported_wordpiece_documents(field, replacement):
    """Build rejects tokenizer state the native path cannot represent."""
    from ..model import _validate_tokenizer

    document = {
        "model": {
            "type": "WordPiece",
            "vocab": {"[UNK]": 0, "a": 1, "": 2},
            "unk_token": "[UNK]",
            "max_input_chars_per_word": 100,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "normalizer": {"type": "BertNormalizer"},
        "padding": None,
        "truncation": None,
        "added_tokens": [],
    }
    _validate_tokenizer(document, 16)
    with pytest.raises(ValueError, match="WordPiece"):
        _validate_tokenizer(document | {field: replacement}, 16)


def test_rejects_shifted_framing_on_nonempty_input(tmp_path, monkeypatch):
    """A valid empty frame must not admit a displaced CLS on real tokens."""
    from tokenizers.processors import TemplateProcessing
    from transformers import AutoTokenizer, BertTokenizer

    from ..model import _tokenizer

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntext\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(vocab))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    config = EncoderConfig.load(config_file(tmp_path))
    _tokenizer(tmp_path, config)
    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single="$A [CLS] [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    assert tokenizer("")["input_ids"] == [2, 3]
    with pytest.raises(ValueError, match="frame nonempty text"):
        _tokenizer(tmp_path, config)
