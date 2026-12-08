# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support, configuration, and tokenizer validation tests for I-BERT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.ibert.config import (
    IBertConfig,
    gpt2_byte_symbols,
    load_config,
    read_bounded_bytes,
    validate_tokenizer_json,
)
from families.ibert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def _minimal_config(**overrides) -> dict:
    base = {
        "model_type": "ibert",
        "architectures": ["IBertForMaskedLM"],
        "vocab_size": 50265,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "hidden_act": "gelu",
        "max_position_embeddings": 514,
        "type_vocab_size": 1,
        "layer_norm_eps": 1e-5,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "quant_mode": False,
    }
    base.update(overrides)
    return base


def _minimal_tokenizer_json(vocab_size: int = 261, **overrides) -> dict:
    symbols = gpt2_byte_symbols()
    vocab: dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    next_id = 4
    for sym in symbols:
        if sym not in vocab:
            vocab[sym] = next_id
            next_id += 1
    mask_id = next_id
    vocab["<mask>"] = mask_id
    next_id += 1
    while next_id < vocab_size:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "special": True, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 1, "special": True, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 2, "special": True, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 3, "special": True, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": mask_id, "special": True, "content": "<mask>", "single_word": False, "lstrip": True, "rstrip": False, "normalized": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": ["</s>", 2],
            "cls": ["<s>", 0],
            "trim_offsets": True,
            "add_prefix_space": False,
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
        "model": {
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    doc.update(overrides)
    return doc


def test_support_matches_ibert_masked_lm_only() -> None:
    meta = ModelMetadata(config=_minimal_config(), model_index={})
    sup = describe(meta)
    assert sup is not None
    assert sup.tasks == ("masked_text_to_token_scores",)
    assert sup.default_task == "masked_text_to_token_scores"
    assert sup.default_precision == "fp32"
    assert [v.precision for v in sup.variants] == ["fp32", "fp16"]

    assert describe(ModelMetadata(config={"model_type": "roberta", "architectures": ["RobertaForMaskedLM"]}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "ibert", "architectures": ["IBertForSequenceClassification"]}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "ibert", "architectures": ["IBertModel"]}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "ibert"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "roberta", "architectures": ["IBertForMaskedLM"]}, model_index={})) is None
    # Match load_config: reject quant_mode=true / non-bool, string architectures, singular architecture.
    assert describe(ModelMetadata(config=_minimal_config(quant_mode=True), model_index={})) is None
    assert describe(ModelMetadata(config=_minimal_config(quant_mode="false"), model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "ibert", "architectures": "IBertForMaskedLM"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "ibert", "architecture": "IBertForMaskedLM"}, model_index={})) is None
    # Omitted quant_mode remains discoverable.
    omitted_qm = _minimal_config()
    del omitted_qm["quant_mode"]
    assert describe(ModelMetadata(config=omitted_qm, model_index={})) is not None


def test_load_config_valid_and_omitted_defaults(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps(_minimal_config()), encoding="utf-8")
    cfg = load_config(tmp_path)
    assert cfg.vocab_size == 50265
    assert cfg.max_usable_sequence_length == 512
    assert cfg.head_dim == 64
    assert cfg.tie_word_embeddings is True

    # Omitted optional fields take IBertConfig defaults.
    minimal = {"model_type": "ibert", "architectures": ["IBertForMaskedLM"]}
    (tmp_path / "config.json").write_text(json.dumps(minimal), encoding="utf-8")
    cfg_default = load_config(tmp_path)
    assert cfg_default.vocab_size == 30522
    assert cfg_default.layer_norm_eps == pytest.approx(1e-12, rel=1e-6)
    assert cfg_default.pad_token_id == 1
    assert cfg_default.max_usable_sequence_length == 510


@pytest.mark.parametrize(
    "overrides",
    [
        {"quant_mode": True},
        {"quant_mode": "false"},
        {"hidden_act": "relu"},
        {"hidden_act": None},
        {"force_dequant": "invalid"},
        {"position_embedding_type": "relative_key"},
        {"hidden_size": 768, "num_attention_heads": 7},
        {"vocab_size": 50265.0},
        {"num_hidden_layers": True},
        {"layer_norm_eps": 0.0},
        {"layer_norm_eps": 1e-50},
        {"layer_norm_eps": 1e40},
        {"layer_norm_eps": float("nan")},
        {"layer_norm_eps": True},
        {"pad_token_id": 50265},
        {"max_position_embeddings": 3, "pad_token_id": 1},
        {"tie_word_embeddings": 1},
    ],
)
def test_load_config_rejects_invalid_fields(tmp_path: Path, overrides: dict) -> None:
    (tmp_path / "config.json").write_text(json.dumps(_minimal_config(**overrides)), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_load_config_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"model_type":"ibert","architectures":["IBertForMaskedLM"],"hidden_size":768,"hidden_size":768}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_config(tmp_path)


def test_validate_tokenizer_json_accepts_valid_and_rejects_defects() -> None:
    cfg = IBertConfig(
        vocab_size=261,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    doc = _minimal_tokenizer_json(vocab_size=261)
    summary = validate_tokenizer_json(json.dumps(doc).encode("utf-8"), cfg)
    assert summary.vocab_size == 261
    assert summary.mask_token_id == 260

    # Reject wrong version.
    bad_ver = _minimal_tokenizer_json(vocab_size=261, version="2.0")
    with pytest.raises(ValueError, match="version"):
        validate_tokenizer_json(json.dumps(bad_ver).encode("utf-8"), cfg)

    # Reject non-null normalizer.
    bad_norm = _minimal_tokenizer_json(vocab_size=261, normalizer={"type": "NFC"})
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer_json(json.dumps(bad_norm).encode("utf-8"), cfg)

    # Reject missing <mask> added token.
    bad_added = _minimal_tokenizer_json(vocab_size=261)
    bad_added["added_tokens"] = bad_added["added_tokens"][:-1]
    with pytest.raises(ValueError, match="<mask>"):
        validate_tokenizer_json(json.dumps(bad_added).encode("utf-8"), cfg)

    # Reject missing GPT-2 byte token.
    bad_byte = _minimal_tokenizer_json(vocab_size=261)
    a_id = bad_byte["model"]["vocab"].pop("a")
    bad_byte["model"]["vocab"]["extra_not_byte"] = a_id
    with pytest.raises(ValueError, match="missing GPT-2 byte token"):
        validate_tokenizer_json(json.dumps(bad_byte).encode("utf-8"), cfg)

    # Reject mixed string and pair merges.
    mixed = _minimal_tokenizer_json(vocab_size=261)
    cfg2 = IBertConfig(**{**cfg.__dict__, "vocab_size": 263})
    mixed["model"]["vocab"]["ab"] = 261
    mixed["model"]["vocab"]["cd"] = 262
    mixed["model"]["merges"] = ["a b", ["c", "d"]]
    with pytest.raises(ValueError, match="mixes"):
        validate_tokenizer_json(json.dumps(mixed).encode("utf-8"), cfg2)

    # Reject duplicate added_tokens IDs (two distinct contents sharing one ID).
    dup_id = _minimal_tokenizer_json(vocab_size=261)
    dup_id["added_tokens"].append(
        {
            "id": 0,
            "special": True,
            "content": "<extra>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
        }
    )
    with pytest.raises(ValueError, match="repeats added token id"):
        validate_tokenizer_json(json.dumps(dup_id).encode("utf-8"), cfg)

    # Reject integer 0 or true for unsupported boolean flags fuse_unk / byte_fallback / ignore_merges.
    for field in ("fuse_unk", "byte_fallback", "ignore_merges"):
        for bad_val in (0, True):
            int_bool = _minimal_tokenizer_json(vocab_size=261)
            int_bool["model"][field] = bad_val
            with pytest.raises(ValueError, match="boolean false"):
                validate_tokenizer_json(json.dumps(int_bool).encode("utf-8"), cfg)

    # Reject explicit null model.type (omitted model.type is valid for v1.0 RoBERTa tokenizer.json).
    null_type = _minimal_tokenizer_json(vocab_size=261)
    null_type["model"]["type"] = None
    with pytest.raises(ValueError, match="model.type"):
        validate_tokenizer_json(json.dumps(null_type).encode("utf-8"), cfg)

    # #version header line is skipped cleanly.
    versioned = _minimal_tokenizer_json(vocab_size=261)
    cfg3 = IBertConfig(**{**cfg.__dict__, "vocab_size": 262})
    versioned["model"]["vocab"]["ab"] = 261
    versioned["model"]["merges"] = ["#version: 0.2", "a b"]
    assert validate_tokenizer_json(json.dumps(versioned).encode("utf-8"), cfg3).vocab_size == 262


    # Base vocab smaller than config.vocab_size with added tokens occupying trailing rows is valid.
    ext_cfg = IBertConfig(**{**cfg.__dict__, "vocab_size": 262})
    ext_doc = _minimal_tokenizer_json(vocab_size=261)
    ext_doc["added_tokens"].append(
        {
            "id": 261,
            "special": True,
            "content": "<extra_row>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
        }
    )
    assert validate_tokenizer_json(json.dumps(ext_doc).encode("utf-8"), ext_cfg).vocab_size == 262

    # Reject gapped ID space (missing an ID in 0..vocab_size-1).
    gap_cfg = IBertConfig(**{**cfg.__dict__, "vocab_size": 263})
    gap_doc = _minimal_tokenizer_json(vocab_size=261)
    gap_doc["added_tokens"].append(
        {
            "id": 262,
            "special": True,
            "content": "<gapped>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
        }
    )
    with pytest.raises(ValueError, match="without gaps"):
        validate_tokenizer_json(json.dumps(gap_doc).encode("utf-8"), gap_cfg)

    # Reject gapped base vocab even if an added token fills the gap.
    gap_base_doc = _minimal_tokenizer_json(vocab_size=261)
    del gap_base_doc["model"]["vocab"]["<pad>"]  # removes id 1; base_size=260 while <mask> stays id 260
    with pytest.raises(ValueError, match="contiguous range"):
        validate_tokenizer_json(json.dumps(gap_base_doc).encode("utf-8"), cfg)

    # Reject NaN/Infinity JSON constants and overflowing floats (e.g. 1e400) even in unused fields.
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        validate_tokenizer_json(b'{"version": "1.0", "extra": NaN}', cfg)
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        validate_tokenizer_json(b'{"version": "1.0", "extra": 1e400}', cfg)


def test_read_bounded_bytes_enforces_size_before_reading(tmp_path: Path, monkeypatch) -> None:
    valid = tmp_path / "ok.json"
    valid.write_bytes(b'{"ok": true}')
    assert read_bounded_bytes(valid, 64, "test file") == b'{"ok": true}'

    oversized = tmp_path / "big.json"
    oversized.write_bytes(b"{" + b" " * 128 + b"}")
    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")

    def _forbid_open(self, *args, **kwargs):
        raise AssertionError(f"read_bounded_bytes must not open invalid-size file {self}")

    monkeypatch.setattr(Path, "open", _forbid_open)
    with pytest.raises(ValueError, match="size must be in"):
        read_bounded_bytes(oversized, 64, "test file")
    with pytest.raises(ValueError, match="size must be in"):
        read_bounded_bytes(empty, 64, "test file")
