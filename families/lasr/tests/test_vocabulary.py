# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary parsing and Metaspace CTC decoding tests for LASR."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.lasr.vocabulary import (
    DECODER,
    SKIP,
    SPACE_MARK,
    TEXT,
    collapse,
    decode,
    read_vocabulary,
)


def _write_unigram_tokenizer(root: Path, *, vocab=None, added_tokens=None, decoder=None,
                             added_tokens_json=None, tok_cfg=None, version="1.0") -> Path:
    if vocab is None:
        vocab = [
            ["<epsilon>", 0.0],
            ["<s>", 0.0],
            ["</s>", 0.0],
            ["<unk>", 0.0],
            [SPACE_MARK, -1.0],
            [SPACE_MARK + "hello", -2.0],
            [SPACE_MARK + "world", -2.0],
            ["s", -3.0],
            [",", -3.0],
        ]
    if added_tokens is None:
        added_tokens = [
            {"id": i, "content": vocab[i][0], "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True}
            for i in range(4)
        ]
    tj = {
        "version": version,
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": SPACE_MARK, "prepend_scheme": "always", "split": True},
            ],
        },
        "post_processor": None,
        "decoder": DECODER if decoder is None else decoder,
        "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": False},
    }
    (root / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    if tok_cfg is not None:
        (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    if added_tokens_json is not None:
        (root / "added_tokens.json").write_text(json.dumps(added_tokens_json), encoding="utf-8")
    return root


def test_read_vocabulary_and_decode_matches_tokenizers(tmp_path: Path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer

    root = _write_unigram_tokenizer(
        tmp_path,
        added_tokens_json={"<extra_id_0>": 9},
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "eos_token": "</s>", "unk_token": "<unk>"},
    )
    vocab = read_vocabulary(root, vocab_size=9, blank_id=0)
    assert vocab.blank_id == 0
    assert [k for k, _ in vocab.entries[:4]] == [SKIP, SKIP, SKIP, SKIP]
    assert vocab.entries[5] == (TEXT, " hello")

    # CTC collapse + decode
    frames = [0, 5, 5, 0, 5, 7, 8, 0, 1, 2, 3, 6, 6, 0]
    collapsed = collapse(frames, blank_id=0)
    assert collapsed == [5, 5, 7, 8, 1, 2, 3, 6]
    lib = Tokenizer.from_file(str(root / "tokenizer.json"))
    assert decode(vocab, collapsed) == lib.decode(collapsed, skip_special_tokens=True)
    assert decode(vocab, collapsed) == "hello hellos, world"
    assert decode(vocab, [0, 1, 2, 3]) == ""
    assert decode(vocab, []) == ""


def test_rejects_bad_version_decoder_and_conflicting_added_tokens(tmp_path: Path):
    pytest.importorskip("tokenizers")
    d1 = tmp_path / "v2"
    d1.mkdir()
    _write_unigram_tokenizer(d1, version="2.0")
    with pytest.raises(NotImplementedError, match="version"):
        read_vocabulary(d1, vocab_size=9, blank_id=0)

    d2 = tmp_path / "dec"
    d2.mkdir()
    _write_unigram_tokenizer(d2, decoder={"type": "Fuse"})
    with pytest.raises(NotImplementedError, match="Metaspace"):
        read_vocabulary(d2, vocab_size=9, blank_id=0)

    d3 = tmp_path / "added_conflict"
    d3.mkdir()
    _write_unigram_tokenizer(d3, added_tokens_json={"<rogue>": 5})
    with pytest.raises(NotImplementedError, match="added_tokens.json"):
        read_vocabulary(d3, vocab_size=9, blank_id=0)

    d4 = tmp_path / "extra_special"
    d4.mkdir()
    _write_unigram_tokenizer(d4, tok_cfg={"extra_special_tokens": ["s"]})
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d4, vocab_size=9, blank_id=0)

    # Separate omitted-EOS check from sentinel-recognition checks so each fails independently.
    d5_eos = tmp_path / "omitted_eos"
    d5_eos.mkdir()
    vocab_eos = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        [SPACE_MARK + "hello", -2.0],
    ]
    added_no_eos = [
        {"id": 0, "content": "<epsilon>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<s>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
    ]
    _write_unigram_tokenizer(
        d5_eos,
        vocab=vocab_eos,
        added_tokens=added_no_eos,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
    )
    with pytest.raises(NotImplementedError, match="</s>"):
        read_vocabulary(d5_eos, vocab_size=5, blank_id=0)

    # Sentinel-recognition check with default extra_ids (omitted) and EOS properly special.
    d5_sentinel = tmp_path / "default_sentinel"
    d5_sentinel.mkdir()
    vocab_sentinel = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["<extra_id_0>", -1.0],
        [SPACE_MARK + "hello", -2.0],
    ]
    _write_unigram_tokenizer(
        d5_sentinel,
        vocab=vocab_sentinel,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    with pytest.raises(NotImplementedError, match="<extra_id_0>"):
        read_vocabulary(d5_sentinel, vocab_size=6, blank_id=0)

    # Large supported extra_ids must stay O(|ctc_tokens|) and still detect <extra_id_0>.
    d5_large = tmp_path / "large_extra_ids"
    d5_large.mkdir()
    _write_unigram_tokenizer(
        d5_large,
        vocab=vocab_sentinel,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 100_000},
    )
    with pytest.raises(NotImplementedError, match="<extra_id_0>"):
        read_vocabulary(d5_large, vocab_size=6, blank_id=0)

    # Explicit extra_special_tokens / additional_special_tokens / legacy extra_special_tokens lists suppress defaults.
    for tag, cfg_extra, legacy_extra in (
        ("empty", {"extra_special_tokens": []}, None),
        ("nonempty", {"extra_special_tokens": ["<epsilon>"]}, None),
        ("empty_wins_over_alias", {"extra_special_tokens": [], "additional_special_tokens": ["<extra_id_0>"]}, None),
        ("alias_empty", {"additional_special_tokens": []}, None),
        ("empty_with_legacy_additional", {"extra_special_tokens": []}, {"additional_special_tokens": []}),
        ("legacy_list", {}, {"extra_special_tokens": ["<epsilon>"]}),
    ):
        d5_extra = tmp_path / f"explicit_extra_{tag}"
        d5_extra.mkdir()
        _write_unigram_tokenizer(
            d5_extra,
            vocab=vocab_sentinel,
            tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", **cfg_extra},
        )
        if legacy_extra is not None:
            (d5_extra / "special_tokens_map.json").write_text(json.dumps(legacy_extra), encoding="utf-8")
        assert len(read_vocabulary(d5_extra, vocab_size=6, blank_id=0).entries) == 6
        try:
            from transformers import LasrTokenizer

            ref_tok = LasrTokenizer.from_pretrained(str(d5_extra))
            assert "<extra_id_0>" not in ref_tok.all_special_tokens
        except ImportError:
            pass

    # Legacy additional_special_tokens=[] in special_tokens_map.json STILL injects default sentinels in Transformers.
    d5_legacy_add = tmp_path / "legacy_additional_empty"
    d5_legacy_add.mkdir()
    _write_unigram_tokenizer(
        d5_legacy_add,
        vocab=vocab_sentinel,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    (d5_legacy_add / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": []}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="<extra_id_0>"):
        read_vocabulary(d5_legacy_add, vocab_size=6, blank_id=0)
    try:
        from transformers import LasrTokenizer

        assert "<extra_id_0>" in LasrTokenizer.from_pretrained(str(d5_legacy_add)).all_special_tokens
    except ImportError:
        pass

    # Named special token looking like a sentinel must not suppress default <extra_id_0> sentinel injection.
    d5_bos_sentinel = tmp_path / "bos_sentinel"
    d5_bos_sentinel.mkdir()
    _write_unigram_tokenizer(
        d5_bos_sentinel,
        vocab=vocab_sentinel,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "bos_token": "<extra_id_99>", "extra_ids": 1},
    )
    with pytest.raises(NotImplementedError, match="<extra_id_0>"):
        read_vocabulary(d5_bos_sentinel, vocab_size=6, blank_id=0)

    # Legacy special_tokens_map.json untagged token dict ({"content": "<epsilon>"}) accepted; special key rejected.
    d_legacy_ok = tmp_path / "legacy_map_ok"
    d_legacy_ok.mkdir()
    _write_unigram_tokenizer(d_legacy_ok, tok_cfg={"tokenizer_class": "LasrTokenizer"})
    (d_legacy_ok / "special_tokens_map.json").write_text(
        json.dumps({"pad_token": {"content": "<epsilon>"}}), encoding="utf-8")
    v_legacy = read_vocabulary(d_legacy_ok, vocab_size=9, blank_id=0)
    assert v_legacy.blank_id == 0
    try:
        from transformers import LasrTokenizer

        assert LasrTokenizer.from_pretrained(str(d_legacy_ok)).pad_token == "<epsilon>"
    except ImportError:
        pass

    for tag, payload in (
        ("plain", {"pad_token": {"content": "<epsilon>", "special": True}}),
        ("tagged", {"pad_token": {"__type": "AddedToken", "content": "<epsilon>", "special": True}}),
    ):
        d_legacy_special = tmp_path / f"legacy_map_special_{tag}"
        d_legacy_special.mkdir()
        _write_unigram_tokenizer(d_legacy_special, tok_cfg={"tokenizer_class": "LasrTokenizer"})
        (d_legacy_special / "special_tokens_map.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="sets special itself"):
            read_vocabulary(d_legacy_special, vocab_size=9, blank_id=0)

    d_legacy_bad = tmp_path / "legacy_map_bad"
    d_legacy_bad.mkdir()
    _write_unigram_tokenizer(d_legacy_bad, tok_cfg={"tokenizer_class": "LasrTokenizer"})
    (d_legacy_bad / "special_tokens_map.json").write_text(
        json.dumps({"pad_token": {"not_content": 123}}), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy token object"):
        read_vocabulary(d_legacy_bad, vocab_size=9, blank_id=0)

    d_legacy_bad_flag = tmp_path / "legacy_map_bad_flag"
    d_legacy_bad_flag.mkdir()
    _write_unigram_tokenizer(d_legacy_bad_flag, tok_cfg={"tokenizer_class": "LasrTokenizer"})
    (d_legacy_bad_flag / "special_tokens_map.json").write_text(
        json.dumps({"pad_token": {"content": "<epsilon>", "lstrip": 123}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a boolean"):
        read_vocabulary(d_legacy_bad_flag, vocab_size=9, blank_id=0)

    # Tagged AddedToken in tokenizer_config.json with non-boolean flag must be rejected.
    d_tagged_bad_flag = tmp_path / "tagged_bad_flag"
    d_tagged_bad_flag.mkdir()
    _write_unigram_tokenizer(
        d_tagged_bad_flag,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": {"__type": "AddedToken", "content": "<epsilon>", "lstrip": 123},
        },
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        read_vocabulary(d_tagged_bad_flag, vocab_size=9, blank_id=0)

    # Custom *_token (both string and tagged AddedToken) overridden by extra_special_tokens dict follows Transformers.
    for tag, raw_custom in (
        ("str", SPACE_MARK + "hello"),
        ("tagged", {"__type": "AddedToken", "content": "s", "single_word": False, "lstrip": False,
                    "rstrip": False, "normalized": False, "special": True}),
    ):
        d_custom_override = tmp_path / f"custom_token_override_{tag}"
        d_custom_override.mkdir()
        _write_unigram_tokenizer(
            d_custom_override,
            tok_cfg={
                "tokenizer_class": "LasrTokenizer",
                "pad_token": "<epsilon>",
                "custom_token": raw_custom,
                "extra_special_tokens": {"custom_token": "<epsilon>"},
            },
        )
        assert len(read_vocabulary(d_custom_override, vocab_size=9, blank_id=0).entries) == 9

    # Tagged custom_token must NOT erase explicit model_specific_special_tokens (two-stage merge precedence).
    d_tagged_plus_explicit = tmp_path / "tagged_plus_explicit_specific"
    d_tagged_plus_explicit.mkdir()
    _write_unigram_tokenizer(
        d_tagged_plus_explicit,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "custom_token": {"__type": "AddedToken", "content": "<epsilon>", "single_word": False,
                             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            "model_specific_special_tokens": {"medical_token": "s"},
        },
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_tagged_plus_explicit, vocab_size=9, blank_id=0)

    # Malformed shadowed tagged AddedToken must still be rejected even when overridden by extra_special_tokens.
    d_malformed_shadowed = tmp_path / "malformed_shadowed_tagged"
    d_malformed_shadowed.mkdir()
    _write_unigram_tokenizer(
        d_malformed_shadowed,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "custom_token": {"__type": "AddedToken", "content": "s", "lstrip": 123},
            "extra_special_tokens": {"custom_token": "<epsilon>"},
        },
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        read_vocabulary(d_malformed_shadowed, vocab_size=9, blank_id=0)

    # clean_up_tokenization_spaces=true must be rejected by read_vocabulary as well.
    d_cleanup = tmp_path / "cleanup_true"
    d_cleanup.mkdir()
    _write_unigram_tokenizer(
        d_cleanup,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "clean_up_tokenization_spaces": True},
    )
    with pytest.raises(NotImplementedError, match="clean_up_tokenization_spaces"):
        read_vocabulary(d_cleanup, vocab_size=9, blank_id=0)

    # Shadowed legacy additional_special_tokens=['s'] with explicit extra_special_tokens=[] and extra_ids=0 is ignored,
    # including untagged dicts that do not register tokens, while active legacy lists still reject untagged dicts
    # and shadowed sentinel-count mismatches or malformed tagged AddedToken entries are still rejected.
    d_shadowed_legacy = tmp_path / "shadowed_legacy_additional"
    d_shadowed_legacy.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_legacy,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0, "extra_special_tokens": []},
    )
    (d_shadowed_legacy / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": ["s", {"content": "s"}]}), encoding="utf-8")
    assert len(read_vocabulary(d_shadowed_legacy, vocab_size=9, blank_id=0).entries) == 9
    try:
        from transformers import LasrTokenizer

        assert "s" not in LasrTokenizer.from_pretrained(str(d_shadowed_legacy)).all_special_tokens
    except ImportError:
        pass

    d_shadowed_mismatch = tmp_path / "shadowed_legacy_mismatch"
    d_shadowed_mismatch.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_mismatch,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 2, "extra_special_tokens": []},
    )
    (d_shadowed_mismatch / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": [{"content": "<extra_id_0>"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="declares 1 <extra_id_\\*> tokens"):
        read_vocabulary(d_shadowed_mismatch, vocab_size=9, blank_id=0)

    d_shadowed_bad_tagged = tmp_path / "shadowed_legacy_bad_tagged"
    d_shadowed_bad_tagged.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_bad_tagged,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0, "extra_special_tokens": []},
    )
    (d_shadowed_bad_tagged / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": [{"__type": "AddedToken", "content": "s", "lstrip": 123}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        read_vocabulary(d_shadowed_bad_tagged, vocab_size=9, blank_id=0)

    d_shadowed_nested_valid = tmp_path / "shadowed_legacy_nested_valid"
    d_shadowed_nested_valid.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_nested_valid,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0, "extra_special_tokens": []},
    )
    (d_shadowed_nested_valid / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": [{"token": {"__type": "AddedToken", "content": "s"}}]}),
        encoding="utf-8",
    )
    assert len(read_vocabulary(d_shadowed_nested_valid, vocab_size=9, blank_id=0).entries) == 9

    d_shadowed_nested_bad_tagged = tmp_path / "shadowed_legacy_nested_bad_tagged"
    d_shadowed_nested_bad_tagged.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_nested_bad_tagged,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0, "extra_special_tokens": []},
    )
    (d_shadowed_nested_bad_tagged / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": [{"token": {"__type": "AddedToken", "content": 123}}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"is not a valid token: 123"):
        read_vocabulary(d_shadowed_nested_bad_tagged, vocab_size=9, blank_id=0)

    with pytest.raises(TypeError, match="vocab_size must be an integer, not bool"):
        read_vocabulary(d_shadowed_nested_valid, vocab_size=True, blank_id=0)
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        read_vocabulary(d_shadowed_nested_valid, vocab_size=0, blank_id=0)

    d_active_untagged = tmp_path / "active_legacy_untagged"
    d_active_untagged.mkdir()
    _write_unigram_tokenizer(
        d_active_untagged,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
    )
    (d_active_untagged / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": [{"content": "s"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a valid token"):
        read_vocabulary(d_active_untagged, vocab_size=9, blank_id=0)

    # Named special token overridden by extra_special_tokens dict replaces the old value.
    d_named_override = tmp_path / "named_token_override"
    d_named_override.mkdir()
    _write_unigram_tokenizer(
        d_named_override,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": SPACE_MARK + "hello",
            "extra_special_tokens": {"eos_token": "</s>"},
        },
    )
    assert len(read_vocabulary(d_named_override, vocab_size=9, blank_id=0).entries) == 9

    # Merging a legacy extra_special_tokens list must preserve dict extra_special_tokens values from tokenizer_config.
    d_legacy_dict_list = tmp_path / "legacy_dict_plus_list"
    d_legacy_dict_list.mkdir()
    _write_unigram_tokenizer(
        d_legacy_dict_list,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": {"custom_key": SPACE_MARK + "hello"},
        },
    )
    (d_legacy_dict_list / "special_tokens_map.json").write_text(
        json.dumps({"extra_special_tokens": ["<epsilon>"]}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_legacy_dict_list, vocab_size=9, blank_id=0)

    # Stale added_tokens.json is ignored when valid added_tokens_decoder is present.
    d_stale_added = tmp_path / "stale_added_modern"
    d_stale_added.mkdir()
    full_decoder = {
        str(i): {
            "content": ["<epsilon>", "<s>", "</s>", "<unk>"][i],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i in range(4)
    }
    _write_unigram_tokenizer(
        d_stale_added,
        added_tokens_json={"<stale_rogue>": 5},
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": full_decoder,
        },
    )
    assert len(read_vocabulary(d_stale_added, vocab_size=9, blank_id=0).entries) == 9

    # Empty non-special piece must be rejected (would break first-token Metaspace leading-space semantics).
    d_empty = tmp_path / "empty_piece"
    d_empty.mkdir()
    vocab_with_empty = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["", -1.0],
        [SPACE_MARK + "hello", -2.0],
    ]
    _write_unigram_tokenizer(
        d_empty,
        vocab=vocab_with_empty,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    with pytest.raises(NotImplementedError, match="empty non-special piece"):
        read_vocabulary(d_empty, vocab_size=6, blank_id=0)

    # Out-of-range added_tokens_decoder entry colliding with CTC token content must be rejected.
    d6 = tmp_path / "decoder_collision"
    d6.mkdir()
    _write_unigram_tokenizer(
        d6,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {
                "9": {
                    "content": SPACE_MARK + "hello",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
            },
        },
    )
    with pytest.raises(NotImplementedError, match="collides with CTC token"):
        read_vocabulary(d6, vocab_size=9, blank_id=0)

    # Malformed out-of-range added_tokens_decoder entry (non-string content) must be rejected.
    d6_bad = tmp_path / "decoder_bad_content"
    d6_bad.mkdir()
    _write_unigram_tokenizer(
        d6_bad,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {"9": {"content": 123, "special": True}},
        },
    )
    with pytest.raises(ValueError, match="non-empty string"):
        read_vocabulary(d6_bad, vocab_size=9, blank_id=0)

    # Dict extra_special_tokens replaces model_specific_special_tokens (overridden CTC token no longer special).
    d8_replace = tmp_path / "dict_replaces_model_specific"
    d8_replace.mkdir()
    _write_unigram_tokenizer(
        d8_replace,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": {"keep": "<epsilon>"},
            "model_specific_special_tokens": {"overridden": SPACE_MARK + "hello"},
        },
    )
    assert len(read_vocabulary(d8_replace, vocab_size=9, blank_id=0).entries) == 9

    # Empty dict extra_special_tokens={} preserves existing model_specific_special_tokens (matching Transformers 5.2.0).
    d8_keep = tmp_path / "empty_dict_preserves_model_specific"
    d8_keep.mkdir()
    _write_unigram_tokenizer(
        d8_keep,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": {},
            "model_specific_special_tokens": {"keep_special": SPACE_MARK + "hello"},
        },
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d8_keep, vocab_size=9, blank_id=0)

    # Empty added_tokens_decoder omits <s> (id 1), which Transformers 5.2.0 does not auto-register as special:
    # reference decoding leaves '<s>' visible, so read_vocabulary must reject it.
    d7 = tmp_path / "empty_decoder_omits_bos"
    d7.mkdir()
    _write_unigram_tokenizer(
        d7,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {},
        },
    )
    with pytest.raises(NotImplementedError, match="omits CTC special tokens"):
        read_vocabulary(d7, vocab_size=9, blank_id=0)
    try:
        from transformers import LasrTokenizer

        assert LasrTokenizer.from_pretrained(str(d7)).decode([0, 1, 2, 3, 5], skip_special_tokens=True) == "<s> hello"
    except ImportError:
        pass

    # Partial added_tokens_decoder that explicitly carries unregistered special token <s> (id 1) while omitting
    # auto-registered <epsilon>/</s>/<unk> matches Transformers 5.2.0 on every CTC id and must be accepted.
    d7_ok = tmp_path / "partial_decoder_with_bos"
    d7_ok.mkdir()
    _write_unigram_tokenizer(
        d7_ok,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {
                "1": {
                    "content": "<s>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
            },
        },
    )
    assert len(read_vocabulary(d7_ok, vocab_size=9, blank_id=0).entries) == 9
    try:
        from transformers import LasrTokenizer

        tok_partial = LasrTokenizer.from_pretrained(str(d7_ok))
        assert [tok_partial.decode([i], skip_special_tokens=True) for i in range(4)] == ["", "", "", ""]
        assert tok_partial.decode([0, 1, 2, 3, 5, 6, 8], skip_special_tokens=True) == "hello world,"
    except ImportError:
        pass

    # Omitting an added-only non-special CTC token (id >= len(model.vocab)) from added_tokens_decoder
    # causes Transformers 5.2.0 to drop/reassign that ID, so read_vocabulary must reject it.
    d7_added_only = tmp_path / "omitted_added_only_ctc"
    d7_added_only.mkdir()
    vocab_small = [["<epsilon>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], [SPACE_MARK + "hello", -1.0]]
    added_extra = [
        {"id": 0, "content": "<epsilon>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<s>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 2, "content": "</s>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 5, "content": "[EXTRA]", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": False},
    ]
    _write_unigram_tokenizer(
        d7_added_only,
        vocab=vocab_small,
        added_tokens=added_extra,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {
                "1": {
                    "content": "<s>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
            },
        },
    )
    with pytest.raises(NotImplementedError, match="omits added-only CTC ids"):
        read_vocabulary(d7_added_only, vocab_size=6, blank_id=0)

    # Tagged AddedToken with special=False in extra_special_tokens does NOT mark <s> special in Transformers 5.2.0,
    # so a partial added_tokens_decoder omitting <s> must still be rejected.
    d7_false_special = tmp_path / "extra_special_false"
    d7_false_special.mkdir()
    _write_unigram_tokenizer(
        d7_false_special,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": [
                {
                    "__type": "AddedToken",
                    "content": "<s>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": False,
                },
            ],
            "added_tokens_decoder": {},
        },
    )
    with pytest.raises(NotImplementedError, match="omits CTC special tokens"):
        read_vocabulary(d7_false_special, vocab_size=9, blank_id=0)
    try:
        from transformers import LasrTokenizer

        assert LasrTokenizer.from_pretrained(str(d7_false_special)).decode([1], skip_special_tokens=True) == "<s>"
    except ImportError:
        pass

    # Huge extra_ids must be rejected before Transformers materializes sentinel lists.
    d_huge_extra = tmp_path / "huge_extra_ids"
    d_huge_extra.mkdir()
    _write_unigram_tokenizer(
        d_huge_extra,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 10**9},
    )
    with pytest.raises(ValueError, match="exceeds maximum supported"):
        read_vocabulary(d_huge_extra, vocab_size=9, blank_id=0)

    # Normal CTC token marked special via model_specific_special_tokens must be rejected.
    d8 = tmp_path / "model_specific"
    d8.mkdir()
    _write_unigram_tokenizer(
        d8,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"medical_token": SPACE_MARK + "hello"},
        },
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d8, vocab_size=9, blank_id=0)

    # Mismatched extra_ids vs legacy special_tokens_map.json additional_special_tokens is rejected like LasrTokenizer;
    # tokenizer_config.json extra_special_tokens is converted beforehand and accepted by LasrTokenizer.
    d9 = tmp_path / "extra_ids_mismatch"
    d9.mkdir()
    _write_unigram_tokenizer(
        d9,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 2},
    )
    (d9 / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": ["<extra_id_0>"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="extra_ids=2"):
        read_vocabulary(d9, vocab_size=9, blank_id=0)

    d9_cfg = tmp_path / "extra_ids_config_list_ok"
    d9_cfg.mkdir()
    _write_unigram_tokenizer(
        d9_cfg,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_ids": 2,
            "extra_special_tokens": ["<extra_id_0>"],
        },
    )
    assert len(read_vocabulary(d9_cfg, vocab_size=9, blank_id=0).entries) == 9
    try:
        from transformers import LasrTokenizer

        assert "<extra_id_0>" in LasrTokenizer.from_pretrained(str(d9_cfg)).all_special_tokens
    except ImportError:
        pass

    # Named special tokens and model_specific_special_tokens carrying AddedToken(special=False) are still
    # promoted to special by Transformers 5.2.0 and must be rejected when targeting a non-special CTC token.
    for tag, extra_cfg in (
        (
            "named_bos_false_special",
            {
                "bos_token": {
                    "__type": "AddedToken",
                    "content": "s",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": False,
                },
            },
        ),
        (
            "model_specific_false_special",
            {
                "model_specific_special_tokens": {
                    "medical_token": {
                        "__type": "AddedToken",
                        "content": "s",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": False,
                    },
                },
            },
        ),
    ):
        d_promoted = tmp_path / tag
        d_promoted.mkdir()
        _write_unigram_tokenizer(
            d_promoted,
            tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", **extra_cfg},
        )
        with pytest.raises(NotImplementedError, match="marks CTC tokens"):
            read_vocabulary(d_promoted, vocab_size=9, blank_id=0)
        try:
            from transformers import LasrTokenizer

            assert LasrTokenizer.from_pretrained(str(d_promoted)).decode([7], skip_special_tokens=True) == ""
        except ImportError:
            pass

    # tokenizer_config.json tokenizer_file redirecting to a different tokenizer file must be rejected.
    d_alt = tmp_path / "tokenizer_file_override"
    d_alt.mkdir()
    alt_vocab = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        [SPACE_MARK, -1.0],
        [SPACE_MARK + "different", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["s", -3.0],
        [",", -3.0],
    ]
    _write_unigram_tokenizer(
        d_alt, vocab=alt_vocab, tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"}
    )
    alt_path = d_alt / "alt_tokenizer.json"
    (d_alt / "tokenizer.json").replace(alt_path)
    _write_unigram_tokenizer(
        d_alt,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "tokenizer_file": str(alt_path),
        },
    )
    with pytest.raises(NotImplementedError, match="tokenizer_file"):
        read_vocabulary(d_alt, vocab_size=9, blank_id=0)
    try:
        from transformers import LasrTokenizer

        assert LasrTokenizer.from_pretrained(str(d_alt)).decode([5], skip_special_tokens=True) == "different"
    except ImportError:
        pass

    # Relative tokenizer_file overrides (resolved against CWD by Transformers) must also be rejected.
    d_rel = tmp_path / "tokenizer_file_relative"
    d_rel.mkdir()
    _write_unigram_tokenizer(
        d_rel,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "tokenizer_file": "tokenizer.json",
        },
    )
    with pytest.raises(NotImplementedError, match="tokenizer_file"):
        read_vocabulary(d_rel, vocab_size=9, blank_id=0)

    # Explicit eos_token=null must be rejected (Transformers LasrTokenizer requires an integer eos_token_id),
    # while omitted eos_token falls back to "</s>".
    d_eos_null = tmp_path / "eos_token_null"
    d_eos_null.mkdir()
    _write_unigram_tokenizer(
        d_eos_null,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "eos_token": None},
    )
    with pytest.raises(ValueError, match="eos_token"):
        read_vocabulary(d_eos_null, vocab_size=9, blank_id=0)
    d_eos_omitted = tmp_path / "eos_token_omitted"
    d_eos_omitted.mkdir()
    _write_unigram_tokenizer(
        d_eos_omitted,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    assert len(read_vocabulary(d_eos_omitted, vocab_size=9, blank_id=0).entries) == 9


def test_tagged_extra_special_default_and_legacy_sidecar_overrides(tmp_path: Path):
    pytest.importorskip("tokenizers")
    from families.lasr.config import resolve

    def _write_minimal_checkpoint(directory: Path, tok_cfg: dict, legacy: dict | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps({
                "model_type": "lasr_ctc",
                "architectures": ["LasrForCTC"],
                "vocab_size": 9,
                "pad_token_id": 0,
                "encoder_config": {
                    "model_type": "lasr_encoder",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "head_dim": 16,
                    "num_mel_bins": 16,
                    "subsampling_conv_channels": 16,
                },
            }),
            encoding="utf-8",
        )
        (directory / "preprocessor_config.json").write_text(
            json.dumps({"feature_extractor_type": "LasrFeatureExtractor", "feature_size": 16}),
            encoding="utf-8",
        )
        _write_unigram_tokenizer(directory, tok_cfg=tok_cfg)
        if legacy is not None:
            (directory / "special_tokens_map.json").write_text(json.dumps(legacy), encoding="utf-8")

    # Tagged AddedToken in extra_special_tokens without an explicit special flag defaults to special=False
    # in Transformers 5.2.0, leaving ordinary CTC token "s" visible during decoding.
    d_default_non_special = tmp_path / "tagged_extra_default_false"
    _write_minimal_checkpoint(
        d_default_non_special,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": [{"__type": "AddedToken", "content": "s"}],
        },
    )
    vocab_default_non_special = read_vocabulary(d_default_non_special, vocab_size=9, blank_id=0)
    assert len(vocab_default_non_special.entries) == 9
    assert decode(vocab_default_non_special, [7]) == "s"

    # Legacy special_tokens_map.json objects omit __type and are promoted to special=True by Transformers 5.2.0.
    d_legacy_special = tmp_path / "legacy_extra_special_obj"
    _write_minimal_checkpoint(
        d_legacy_special,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"extra_special_tokens": [{"content": "s"}]},
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_legacy_special, vocab_size=9, blank_id=0)

    # Explicit special=True on a tagged AddedToken in extra_special_tokens still marks "s" special and is rejected.
    d_explicit_true = tmp_path / "tagged_extra_true"
    _write_minimal_checkpoint(
        d_explicit_true,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": [{"__type": "AddedToken", "content": "s", "special": True}],
        },
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_explicit_true, vocab_size=9, blank_id=0)

    # tokenizer_file override in active special_tokens_map.json (no added_tokens_decoder) must be rejected.
    d_sidecar_alt = tmp_path / "sidecar_tokenizer_file"
    alt_vocab = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        [SPACE_MARK, -1.0],
        [SPACE_MARK + "different", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["s", -3.0],
        [",", -3.0],
    ]
    d_sidecar_alt.mkdir()
    _write_unigram_tokenizer(
        d_sidecar_alt, vocab=alt_vocab, tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"}
    )
    alt_path = d_sidecar_alt / "alt_tokenizer.json"
    (d_sidecar_alt / "tokenizer.json").replace(alt_path)
    _write_minimal_checkpoint(
        d_sidecar_alt,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"tokenizer_file": str(alt_path)},
    )
    with pytest.raises(NotImplementedError, match="tokenizer_file"):
        read_vocabulary(d_sidecar_alt, vocab_size=9, blank_id=0)

    # When added_tokens_decoder is present, special_tokens_map.json is ignored by Transformers 5.2.0.
    modern_decoder = {
        "0": {"content": "<epsilon>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        "1": {"content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        "2": {"content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        "3": {"content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    }
    d_sidecar_ignored = tmp_path / "sidecar_ignored_by_modern"
    _write_minimal_checkpoint(
        d_sidecar_ignored,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": modern_decoder,
        },
        legacy={"tokenizer_file": str(alt_path), "clean_up_tokenization_spaces": True},
    )
    assert resolve(d_sidecar_ignored).vocab_size == 9
    assert len(read_vocabulary(d_sidecar_ignored, vocab_size=9, blank_id=0).entries) == 9

    # Effective clean_up_tokenization_spaces must agree between resolve() and read_vocabulary():
    # active sidecar overriding true -> false is accepted by both; modern decoder disabling that sidecar rejects both.
    d_cleanup_false_override = tmp_path / "cleanup_sidecar_false"
    _write_minimal_checkpoint(
        d_cleanup_false_override,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "clean_up_tokenization_spaces": True,
        },
        legacy={"clean_up_tokenization_spaces": False},
    )
    assert resolve(d_cleanup_false_override).vocab_size == 9
    assert len(read_vocabulary(d_cleanup_false_override, vocab_size=9, blank_id=0).entries) == 9

    d_cleanup_modern_true = tmp_path / "cleanup_modern_ignores_false"
    _write_minimal_checkpoint(
        d_cleanup_modern_true,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "clean_up_tokenization_spaces": True,
            "added_tokens_decoder": modern_decoder,
        },
        legacy={"clean_up_tokenization_spaces": False},
    )
    with pytest.raises(NotImplementedError, match="clean_up_tokenization_spaces"):
        resolve(d_cleanup_modern_true)
    with pytest.raises(NotImplementedError, match="clean_up_tokenization_spaces"):
        read_vocabulary(d_cleanup_modern_true, vocab_size=9, blank_id=0)

    d_cleanup_sidecar_true = tmp_path / "cleanup_sidecar_true"
    _write_minimal_checkpoint(
        d_cleanup_sidecar_true,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "clean_up_tokenization_spaces": False,
        },
        legacy={"clean_up_tokenization_spaces": True},
    )
    with pytest.raises(NotImplementedError, match="clean_up_tokenization_spaces"):
        resolve(d_cleanup_sidecar_true)
    with pytest.raises(NotImplementedError, match="clean_up_tokenization_spaces"):
        read_vocabulary(d_cleanup_sidecar_true, vocab_size=9, blank_id=0)

    # Active sidecar fast_tokenizer_files=[] must NOT mask tokenizer_config.json fast_tokenizer_files;
    # non-list values like null or false must also be rejected.
    d_fast_mask = tmp_path / "fast_tokenizer_files_masked"
    _write_minimal_checkpoint(
        d_fast_mask,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "fast_tokenizer_files": ["tokenizer.1.0.json"],
        },
        legacy={"fast_tokenizer_files": []},
    )
    (d_fast_mask / "tokenizer.1.0.json").write_text(alt_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="fast_tokenizer_files"):
        read_vocabulary(d_fast_mask, vocab_size=9, blank_id=0)

    for tag, bad_fast in (("null", None), ("false", False)):
        d_fast_bad = tmp_path / f"fast_tokenizer_files_{tag}"
        _write_minimal_checkpoint(
            d_fast_bad,
            tok_cfg={
                "tokenizer_class": "LasrTokenizer",
                "pad_token": "<epsilon>",
                "fast_tokenizer_files": bad_fast,
            },
        )
        with pytest.raises(ValueError, match="fast_tokenizer_files"):
            read_vocabulary(d_fast_bad, vocab_size=9, blank_id=0)

    # tokenizer_file=null in tokenizer_config.json is accepted (Transformers fills resolved path),
    # while explicit tokenizer_file=null in an active sidecar clears it and must be rejected.
    d_cfg_null_tok = tmp_path / "config_tokenizer_file_null"
    _write_minimal_checkpoint(
        d_cfg_null_tok,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "tokenizer_file": None},
    )
    assert len(read_vocabulary(d_cfg_null_tok, vocab_size=9, blank_id=0).entries) == 9

    d_null_tok = tmp_path / "sidecar_tokenizer_file_null"
    _write_minimal_checkpoint(
        d_null_tok,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"tokenizer_file": None},
    )
    with pytest.raises(NotImplementedError, match="tokenizer_file"):
        read_vocabulary(d_null_tok, vocab_size=9, blank_id=0)

    # Non-empty or null init_inputs in tokenizer_config.json cannot be masked by an active sidecar's init_inputs=[],
    # while empty init_inputs=[] is accepted.
    d_init_inputs = tmp_path / "init_inputs_nonempty"
    _write_minimal_checkpoint(
        d_init_inputs,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "init_inputs": ["s"]},
    )
    with pytest.raises(NotImplementedError, match="init_inputs"):
        read_vocabulary(d_init_inputs, vocab_size=9, blank_id=0)

    d_init_masked = tmp_path / "init_inputs_masked"
    _write_minimal_checkpoint(
        d_init_masked,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "init_inputs": ["s"]},
        legacy={"init_inputs": []},
    )
    with pytest.raises(NotImplementedError, match="init_inputs"):
        read_vocabulary(d_init_masked, vocab_size=9, blank_id=0)

    d_init_null = tmp_path / "init_inputs_null"
    _write_minimal_checkpoint(
        d_init_null,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "init_inputs": None},
    )
    with pytest.raises(ValueError, match="init_inputs"):
        read_vocabulary(d_init_null, vocab_size=9, blank_id=0)

    d_init_inputs_empty = tmp_path / "init_inputs_empty"
    _write_minimal_checkpoint(
        d_init_inputs_empty,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "init_inputs": []},
    )
    assert len(read_vocabulary(d_init_inputs_empty, vocab_size=9, blank_id=0).entries) == 9

    # Explicit extra_special_tokens=null suppresses default <extra_id_*> sentinels, whereas omitting it registers them.
    sentinel_vocab = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["<extra_id_0>", -1.0],
        [SPACE_MARK + "hello", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["s", -3.0],
        [",", -3.0],
    ]
    d_extra_null = tmp_path / "extra_special_null"
    d_extra_null.mkdir()
    _write_unigram_tokenizer(
        d_extra_null,
        vocab=sentinel_vocab,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": None},
    )
    assert len(read_vocabulary(d_extra_null, vocab_size=9, blank_id=0).entries) == 9

    d_extra_omitted = tmp_path / "extra_special_omitted"
    d_extra_omitted.mkdir()
    _write_unigram_tokenizer(
        d_extra_omitted,
        vocab=sentinel_vocab,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_extra_omitted, vocab_size=9, blank_id=0)

    # Legacy added_tokens.json matching a plain-string pre-override named special token promotes it to special,
    # whereas a tagged AddedToken pre-override eos_token is not promoted (and tokenizer.json non-special overwrites it).
    d_added_preoverride = tmp_path / "added_tokens_preoverride_special"
    _write_minimal_checkpoint(
        d_added_preoverride,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": "s",
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
    )
    (d_added_preoverride / "added_tokens.json").write_text(json.dumps({"s": 7}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_added_preoverride, vocab_size=9, blank_id=0)

    d_added_tagged_preoverride = tmp_path / "added_tokens_tagged_preoverride"
    _write_minimal_checkpoint(
        d_added_tagged_preoverride,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": {"__type": "AddedToken", "content": "s", "special": True},
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
    )
    (d_added_tagged_preoverride / "added_tokens.json").write_text(json.dumps({"s": 7}), encoding="utf-8")
    assert decode(read_vocabulary(d_added_tagged_preoverride, vocab_size=9, blank_id=0), [7]) == "s"

    # Legacy special_tokens_map.json additional_special_tokens with tagged AddedToken(special=False) leaves "s" visible.
    d_legacy_tagged_non_special = tmp_path / "legacy_additional_tagged_non_special"
    _write_minimal_checkpoint(
        d_legacy_tagged_non_special,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
        legacy={"additional_special_tokens": [{"__type": "AddedToken", "content": "s", "special": False}]},
    )
    assert decode(read_vocabulary(d_legacy_tagged_non_special, vocab_size=9, blank_id=0), [7]) == "s"
    # Legacy special_tokens_map.json eos_token object overridden by model_specific_special_tokens still promotes
    # matching added_tokens.json entries to special in Transformers.
    d_legacy_obj_preoverride = tmp_path / "added_tokens_legacy_obj_preoverride"
    _write_minimal_checkpoint(
        d_legacy_obj_preoverride,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
        legacy={"eos_token": {"content": "s"}},
    )
    (d_legacy_obj_preoverride / "added_tokens.json").write_text(json.dumps({"s": 7}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_legacy_obj_preoverride, vocab_size=9, blank_id=0)

    # Legacy special_tokens_map.json additional_special_tokens with untagged dict is invalid in Transformers.
    d_legacy_untagged_additional = tmp_path / "legacy_additional_untagged_obj"
    _write_minimal_checkpoint(
        d_legacy_untagged_additional,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
        legacy={"additional_special_tokens": [{"content": "<epsilon>"}]},
    )
    with pytest.raises(ValueError, match="additional_special_tokens"):
        read_vocabulary(d_legacy_untagged_additional, vocab_size=9, blank_id=0)

    # Plain extra_special_tokens=["s"] with added_tokens_decoder supplying special=False keeps "s" visible.
    d_decoder_overrides_extra = tmp_path / "decoder_overrides_extra_special"
    _write_minimal_checkpoint(
        d_decoder_overrides_extra,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": ["s"],
            "added_tokens_decoder": {
                "0": {"content": "<epsilon>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "1": {"content": "<s>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "2": {"content": "</s>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "3": {"content": "<unk>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "7": {"content": "s", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": False},
            },
        },
    )
    tok_dec = json.loads((d_decoder_overrides_extra / "tokenizer.json").read_text(encoding="utf-8"))
    tok_dec["added_tokens"].append(
        {"id": 7, "content": "s", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
    )
    (d_decoder_overrides_extra / "tokenizer.json").write_text(json.dumps(tok_dec), encoding="utf-8")
    assert decode(read_vocabulary(d_decoder_overrides_extra, vocab_size=9, blank_id=0), [7]) == "s"

    # Legacy special_tokens_map.json additional_special_tokens object form is rejected by LASR.
    d_legacy_obj_additional = tmp_path / "legacy_additional_dict"
    _write_minimal_checkpoint(
        d_legacy_obj_additional,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
        legacy={"additional_special_tokens": {"content": "<epsilon>"}},
    )
    with pytest.raises(ValueError, match="additional_special_tokens"):
        read_vocabulary(d_legacy_obj_additional, vocab_size=9, blank_id=0)

    # Without added_tokens_decoder, tokenizer.json added_tokens special=False keeps "s" visible under extra_special_tokens.
    d_legacy_decoder_overrides_extra = tmp_path / "legacy_decoder_overrides_extra_special"
    _write_minimal_checkpoint(
        d_legacy_decoder_overrides_extra,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": ["s"]},
    )
    tok_leg = json.loads((d_legacy_decoder_overrides_extra / "tokenizer.json").read_text(encoding="utf-8"))
    tok_leg["added_tokens"].append(
        {"id": 7, "content": "s", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
    )
    (d_legacy_decoder_overrides_extra / "tokenizer.json").write_text(json.dumps(tok_leg), encoding="utf-8")
    assert decode(read_vocabulary(d_legacy_decoder_overrides_extra, vocab_size=9, blank_id=0), [7]) == "s"

    # Constructor defaults (eos_token="</s>") must not enter pre_override_named when omitted from config.
    d_omitted_eos_override = tmp_path / "omitted_eos_overridden_with_added_json"
    d_omitted_eos_override.mkdir()
    vocab_with_ordinary_eos = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["<unk>", 0.0],
        ["▁", -1.0],
        [SPACE_MARK + "hello", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["</s>", -3.0],
        [",", -3.0],
    ]
    _write_unigram_tokenizer(
        d_omitted_eos_override,
        vocab=vocab_with_ordinary_eos,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"eos_token": "<s>"},
        },
    )
    (d_omitted_eos_override / "added_tokens.json").write_text(json.dumps({"</s>": 7}), encoding="utf-8")
    assert decode(read_vocabulary(d_omitted_eos_override, vocab_size=9, blank_id=0), [7]) == "</s>"

    d_added_overwritten = tmp_path / "added_tokens_overwritten_by_tokenizer_json"
    _write_minimal_checkpoint(
        d_added_overwritten,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": "s",
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
    )
    tok_data = json.loads((d_added_overwritten / "tokenizer.json").read_text(encoding="utf-8"))
    tok_data["added_tokens"].append(
        {"id": 7, "content": "s", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
    )
    (d_added_overwritten / "tokenizer.json").write_text(json.dumps(tok_data), encoding="utf-8")
    (d_added_overwritten / "added_tokens.json").write_text(json.dumps({"s": 7}), encoding="utf-8")
    assert decode(read_vocabulary(d_added_overwritten, vocab_size=9, blank_id=0), [7]) == "s"

    # Explicit extra_special_tokens=null shadows legacy additional_special_tokens=['s'] (with extra_ids=0).
    d_extra_null_shadow = tmp_path / "extra_special_null_shadows_legacy"
    _write_minimal_checkpoint(
        d_extra_null_shadow,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_ids": 0,
            "extra_special_tokens": None,
        },
        legacy={"additional_special_tokens": ["s"]},
    )
    assert decode(read_vocabulary(d_extra_null_shadow, vocab_size=9, blank_id=0), [7]) == "s"

    # Non-null gguf_file in tokenizer_config.json or active special_tokens_map.json must be rejected.
    for tag, tok_extra, leg_extra in (
        ("cfg", {"gguf_file": "model.gguf"}, None),
        ("legacy", {}, {"gguf_file": "model.gguf"}),
    ):
        d_gguf = tmp_path / f"gguf_override_{tag}"
        _write_minimal_checkpoint(
            d_gguf,
            tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", **tok_extra},
            legacy=leg_extra,
        )
        with pytest.raises(NotImplementedError, match="gguf_file"):
            read_vocabulary(d_gguf, vocab_size=9, blank_id=0)


def test_tokenizer_sidecar_parity_with_transformers(tmp_path: Path):
    """Cross-check LASR special-token precedence directly against Transformers LasrTokenizer."""
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "LasrTokenizer"):
        pytest.skip("installed transformers predates LasrTokenizer")
    from transformers import LasrTokenizer

    def _make(
        name: str,
        tok_cfg: dict,
        *,
        legacy: dict | None = None,
        added_json: dict | None = None,
        extra_added_tokens: list[dict] | None = None,
        vocab: list | None = None,
    ) -> Path:
        directory = tmp_path / name
        directory.mkdir(parents=True, exist_ok=True)
        _write_unigram_tokenizer(directory, vocab=vocab, tok_cfg=tok_cfg)
        if extra_added_tokens:
            tok_data = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
            tok_data["added_tokens"].extend(extra_added_tokens)
            (directory / "tokenizer.json").write_text(json.dumps(tok_data), encoding="utf-8")
        if legacy is not None:
            (directory / "special_tokens_map.json").write_text(json.dumps(legacy), encoding="utf-8")
        if added_json is not None:
            (directory / "added_tokens.json").write_text(json.dumps(added_json), encoding="utf-8")
        return directory

    d_default_non_special = _make(
        "tagged_extra_default_false",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": [{"__type": "AddedToken", "content": "s"}],
        },
    )
    assert LasrTokenizer.from_pretrained(str(d_default_non_special)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_default_non_special, vocab_size=9, blank_id=0), [7]) == "s"

    d_str_preoverride = _make(
        "added_tokens_str_preoverride",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": "s",
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
        added_json={"s": 7},
    )
    assert LasrTokenizer.from_pretrained(str(d_str_preoverride)).decode([7], skip_special_tokens=True) == ""
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_str_preoverride, vocab_size=9, blank_id=0)

    d_legacy_obj_preoverride = _make(
        "added_tokens_legacy_obj_preoverride",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
        legacy={"eos_token": {"content": "s"}},
        added_json={"s": 7},
    )
    assert LasrTokenizer.from_pretrained(str(d_legacy_obj_preoverride)).decode([7], skip_special_tokens=True) == ""
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_legacy_obj_preoverride, vocab_size=9, blank_id=0)

    d_tagged_preoverride = _make(
        "added_tokens_tagged_preoverride",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "eos_token": {"__type": "AddedToken", "content": "s", "special": True},
            "model_specific_special_tokens": {"eos_token": "</s>"},
        },
        added_json={"s": 7},
    )
    assert LasrTokenizer.from_pretrained(str(d_tagged_preoverride)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_tagged_preoverride, vocab_size=9, blank_id=0), [7]) == "s"

    d_legacy_tagged_non_special = _make(
        "legacy_additional_tagged_non_special",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
        legacy={"additional_special_tokens": [{"__type": "AddedToken", "content": "s", "special": False}]},
    )
    assert LasrTokenizer.from_pretrained(str(d_legacy_tagged_non_special)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_legacy_tagged_non_special, vocab_size=9, blank_id=0), [7]) == "s"

    non_special_s = [
        {"id": 7, "content": "s", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
    ]
    d_decoder_overrides_extra = _make(
        "decoder_overrides_extra_special",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_special_tokens": ["s"],
            "added_tokens_decoder": {
                "0": {"content": "<epsilon>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "1": {"content": "<s>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "2": {"content": "</s>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "3": {"content": "<unk>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
                "7": {"content": "s", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": False},
            },
        },
        extra_added_tokens=non_special_s,
    )
    assert LasrTokenizer.from_pretrained(str(d_decoder_overrides_extra)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_decoder_overrides_extra, vocab_size=9, blank_id=0), [7]) == "s"

    d_legacy_decoder_overrides_extra = _make(
        "legacy_decoder_overrides_extra_special",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": ["s"]},
        extra_added_tokens=non_special_s,
    )
    assert (
        LasrTokenizer.from_pretrained(str(d_legacy_decoder_overrides_extra)).decode([7], skip_special_tokens=True)
        == "s"
    )
    assert decode(read_vocabulary(d_legacy_decoder_overrides_extra, vocab_size=9, blank_id=0), [7]) == "s"

    vocab_with_ordinary_eos = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["<unk>", 0.0],
        ["▁", -1.0],
        [SPACE_MARK + "hello", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["</s>", -3.0],
        [",", -3.0],
    ]
    d_omitted_eos_override = _make(
        "omitted_eos_overridden_with_added_json",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"eos_token": "<s>"},
        },
        added_json={"</s>": 7},
        vocab=vocab_with_ordinary_eos,
    )
    assert LasrTokenizer.from_pretrained(str(d_omitted_eos_override)).decode([7], skip_special_tokens=True) == "</s>"
    assert decode(read_vocabulary(d_omitted_eos_override, vocab_size=9, blank_id=0), [7]) == "</s>"

    # Legacy added_tokens.json registering a CTC token as non-special keeps it visible under additional_special_tokens.
    d_added_overrides_additional = _make(
        "added_tokens_json_overrides_additional_special",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0},
        legacy={"additional_special_tokens": ["s"]},
        added_json={"s": 7},
    )
    assert (
        LasrTokenizer.from_pretrained(str(d_added_overrides_additional)).decode([7], skip_special_tokens=True) == "s"
    )
    assert decode(read_vocabulary(d_added_overrides_additional, vocab_size=9, blank_id=0), [7]) == "s"

    # Legacy sidecar init_inputs / fast_tokenizer_files are ignored by Transformers (only tokenizer_config.json applies).
    d_legacy_loader_fields = _make(
        "legacy_sidecar_loader_fields_ignored",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"init_inputs": ["s"], "fast_tokenizer_files": ["other.json"]},
    )
    assert LasrTokenizer.from_pretrained(str(d_legacy_loader_fields)).decode([7], skip_special_tokens=True) == "s"
    vocab_loader = read_vocabulary(d_legacy_loader_fields, vocab_size=9, blank_id=0)
    assert decode(vocab_loader, [7]) == "s"

    # extra_special_tokens=["s"] + added_tokens.json={"s": 7} promotes "s" to special in Transformers
    # (unless tokenizer.json added_tokens re-declares "s" with special=False).
    d_extra_added_promotes = _make(
        "extra_special_added_json_promotes",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": ["s"]},
        added_json={"s": 7},
    )
    assert LasrTokenizer.from_pretrained(str(d_extra_added_promotes)).decode([7], skip_special_tokens=True) == ""
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_extra_added_promotes, vocab_size=9, blank_id=0)

    d_extra_added_overwritten = _make(
        "extra_special_added_json_overwritten",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": ["s"]},
        added_json={"s": 7},
        extra_added_tokens=non_special_s,
    )
    assert LasrTokenizer.from_pretrained(str(d_extra_added_overwritten)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_extra_added_overwritten, vocab_size=9, blank_id=0), [7]) == "s"

    # Legacy extra_special_tokens dict replaces config's extra_special_tokens list so default <extra_id_0> is registered.
    sentinel_vocab = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["<extra_id_0>", -1.0],
        [SPACE_MARK + "hello", -2.0],
        [SPACE_MARK + "world", -2.0],
        ["s", -3.0],
        [",", -3.0],
    ]
    d_legacy_dict_replaces_list = _make(
        "legacy_extra_dict_replaces_config_list",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": []},
        legacy={"extra_special_tokens": {"custom_token": "<custom>"}},
        vocab=sentinel_vocab,
    )
    assert LasrTokenizer.from_pretrained(str(d_legacy_dict_replaces_list)).decode([4], skip_special_tokens=True) == ""
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d_legacy_dict_replaces_list, vocab_size=9, blank_id=0)

    # Legacy extra_special_tokens list object {"content": "s"} + added_tokens.json promotes "s" to special.
    d_legacy_extra_list_added = _make(
        "legacy_extra_list_obj_added_json",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"extra_special_tokens": [{"content": "s"}]},
        added_json={"s": 7},
    )
    assert LasrTokenizer.from_pretrained(str(d_legacy_extra_list_added)).decode([7], skip_special_tokens=True) == ""
    with pytest.raises(NotImplementedError, match="promotes CTC token"):
        read_vocabulary(d_legacy_extra_list_added, vocab_size=9, blank_id=0)

    # Legacy extra_special_tokens dict value with untagged object is invalid in Transformers 5.2.0 and rejected here.
    d_legacy_extra_dict_untagged = _make(
        "legacy_extra_dict_untagged_obj",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        legacy={"extra_special_tokens": {"custom_token": {"content": "<epsilon>"}}},
    )
    with pytest.raises(ValueError, match="model_specific_special_tokens.custom_token"):
        read_vocabulary(d_legacy_extra_dict_untagged, vocab_size=9, blank_id=0)

    # Malformed extra_special_tokens (string or false) must be rejected even when an active legacy sidecar merges a list.
    for tag, bad_extra in (("str", "abc"), ("false", False)):
        d_bad_extra_merge = _make(
            f"bad_extra_merge_{tag}",
            {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_special_tokens": bad_extra},
            legacy={"extra_special_tokens": ["<custom>"]},
        )
        with pytest.raises(ValueError, match="extra_special_tokens"):
            read_vocabulary(d_bad_extra_merge, vocab_size=9, blank_id=0)

    # added_tokens.json rejects empty token strings and duplicate IDs even above the CTC range.
    d_empty_added = _make(
        "added_tokens_empty_content",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        added_json={"": 10},
    )
    with pytest.raises(ValueError, match="empty or non-string"):
        read_vocabulary(d_empty_added, vocab_size=9, blank_id=0)

    d_dup_added = _make(
        "added_tokens_duplicate_id",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        added_json={"<a1>": 10, "<a2>": 10},
    )
    with pytest.raises(ValueError, match="duplicate id 10"):
        read_vocabulary(d_dup_added, vocab_size=9, blank_id=0)

    # Stale added_tokens.json entry overwritten at the same ID by tokenizer.json is accepted cleanly.
    d_stale_overwritten = _make(
        "added_tokens_stale_id_overwritten",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
        added_json={"stale_piece": 7},
        extra_added_tokens=non_special_s,
    )
    assert LasrTokenizer.from_pretrained(str(d_stale_overwritten)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_stale_overwritten, vocab_size=9, blank_id=0), [7]) == "s"

    # model_specific_special_tokens with null value for a named slot must be rejected.
    d_null_specific = _make(
        "model_specific_null_named",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"bos_token": None},
        },
    )
    with pytest.raises(ValueError, match="model_specific_special_tokens.bos_token"):
        read_vocabulary(d_null_specific, vocab_size=9, blank_id=0)

    # Active special_tokens_map.json gguf_file=null clears tokenizer_config.json gguf_file.
    d_gguf_cleared = _make(
        "gguf_cleared_by_legacy",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "gguf_file": "model.gguf"},
        legacy={"gguf_file": None},
    )
    assert LasrTokenizer.from_pretrained(str(d_gguf_cleared)).decode([7], skip_special_tokens=True) == "s"
    assert decode(read_vocabulary(d_gguf_cleared, vocab_size=9, blank_id=0), [7]) == "s"

    # Legacy path requires tokenizer.json to include added_tokens as a list (omission rejected vs empty list).
    d_missing_added_field = _make(
        "missing_added_tokens_field",
        {"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"},
    )
    tok_missing = json.loads((d_missing_added_field / "tokenizer.json").read_text(encoding="utf-8"))
    tok_missing.pop("added_tokens")
    (d_missing_added_field / "tokenizer.json").write_text(json.dumps(tok_missing), encoding="utf-8")
    with pytest.raises(ValueError, match="added_tokens"):
        read_vocabulary(d_missing_added_field, vocab_size=9, blank_id=0)

    # Non-dict model_specific_special_tokens must not be coerced by a legacy extra_special_tokens dict merge.
    d_bad_specific_merge = _make(
        "bad_model_specific_merge",
        {
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": [["k", "v"]],
        },
        legacy={"extra_special_tokens": {"custom_token": "<custom>"}},
    )
    with pytest.raises(ValueError, match="model_specific_special_tokens"):
        read_vocabulary(d_bad_specific_merge, vocab_size=9, blank_id=0)


def test_collapse_decode_and_blank_id_require_strict_integers(tmp_path: Path):
    """collapse(), decode(), and read_vocabulary(blank_id=...) reject floats, bools, numpy bools, and out-of-range IDs."""
    pytest.importorskip("tokenizers")
    import numpy as np

    d = tmp_path / "strict_int_vocab"
    d.mkdir()
    _write_unigram_tokenizer(d, tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>"})
    vocab = read_vocabulary(d, vocab_size=9, blank_id=0)

    for bad_blank in (0.0, False, np.bool_(False)):
        with pytest.raises(TypeError):
            read_vocabulary(d, vocab_size=9, blank_id=bad_blank)
        with pytest.raises(TypeError):
            collapse([7], blank_id=bad_blank)

    for bad_frame in (7.9, False, True, np.bool_(True)):
        with pytest.raises(TypeError):
            collapse([bad_frame], blank_id=0)
        with pytest.raises(TypeError):
            decode(vocab, [bad_frame])

    for bad_id in (-1, 9):
        with pytest.raises(ValueError, match="out of range"):
            decode(vocab, [bad_id])

    assert collapse([np.int64(0), np.int64(7), np.int64(7), np.int64(0)], blank_id=np.int64(0)) == [7]
    assert decode(vocab, [np.int64(7)]) == "s"
