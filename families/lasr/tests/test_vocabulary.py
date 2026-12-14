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

    # Shadowed legacy additional_special_tokens=['s'] with explicit extra_special_tokens=[] and extra_ids=0 is ignored.
    d_shadowed_legacy = tmp_path / "shadowed_legacy_additional"
    d_shadowed_legacy.mkdir()
    _write_unigram_tokenizer(
        d_shadowed_legacy,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 0, "extra_special_tokens": []},
    )
    (d_shadowed_legacy / "special_tokens_map.json").write_text(
        json.dumps({"additional_special_tokens": ["s"]}), encoding="utf-8")
    assert len(read_vocabulary(d_shadowed_legacy, vocab_size=9, blank_id=0).entries) == 9
    try:
        from transformers import LasrTokenizer

        assert "s" not in LasrTokenizer.from_pretrained(str(d_shadowed_legacy)).all_special_tokens
    except ImportError:
        pass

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
