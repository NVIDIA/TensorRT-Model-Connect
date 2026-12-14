# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tokenizer validation and native C++ tokenizer parity tests for DeepSeek-V4."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.deepseek_v4.model import _TOKENIZER_PATTERNS, _bundled_notice_bytes, _tokenizer_assets


def _minimal_tokenizer_json() -> dict:
    from tokenizers import pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {sym: idx for idx, sym in enumerate(alphabet)}
    base_len = len(vocab)
    vocab["ab"] = base_len
    vocab["abc"] = base_len + 1
    added = [
        {
            "id": base_len + 2,
            "content": "<｜begin▁of▁sentence｜>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": base_len + 3,
            "content": "<｜end▁of▁sentence｜>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": base_len + 4,
            "content": "<｜User｜>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
            "special": False,
        },
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pat},
                    "behavior": "Isolated",
                    "invert": False,
                }
                for pat in _TOKENIZER_PATTERNS
            ]
            + [
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                }
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": ["a b", "ab c"],
        },
    }


def _write_dir(tmp_path: Path, tok: dict, eos_id: int = 259) -> Path:
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": {"__type": "AddedToken", "content": "<｜begin▁of▁sentence｜>"},
                "eos_token": {"__type": "AddedToken", "content": "<｜end▁of▁sentence｜>"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": eos_id}), encoding="utf-8"
    )
    return tmp_path


def test_valid_tokenizer_assets_accepted(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    tok = _minimal_tokenizer_json()
    _write_dir(tmp_path, tok, eos_id=0)
    raw_bytes, stop_ids = _tokenizer_assets(tmp_path, vocab_size=261)
    assert raw_bytes and stop_ids == [0]

    omit_dir = tmp_path / "omit_eos"
    omit_dir.mkdir()
    _write_dir(omit_dir, tok, eos_id=259)
    (omit_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="explicitly define eos_token_id"):
        _tokenizer_assets(omit_dir, vocab_size=261)


def test_rejects_vocab_exceeding_embedding_rows(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    _write_dir(tmp_path, _minimal_tokenizer_json(), eos_id=259)
    with pytest.raises(ValueError, match="outside the embedding table"):
        _tokenizer_assets(tmp_path, vocab_size=260)


def test_rejects_duplicate_merge_and_bad_added_flag(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    tok = _minimal_tokenizer_json()
    tok["model"]["merges"] = ["a b", "a b"]
    _write_dir(tmp_path, tok)
    with pytest.raises(ValueError, match="repeats merge"):
        _tokenizer_assets(tmp_path, vocab_size=261)

    tok2 = _minimal_tokenizer_json()
    tok2["added_tokens"][0]["lstrip"] = True
    bad = tmp_path / "bad_flag"
    bad.mkdir()
    _write_dir(bad, tok2)
    with pytest.raises(ValueError, match="unsupported added token"):
        _tokenizer_assets(bad, vocab_size=261)

    bos_dir = tmp_path / "add_bos"
    bos_dir.mkdir()
    _write_dir(bos_dir, _minimal_tokenizer_json())
    (bos_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": True,
                "eos_token": {"__type": "AddedToken", "content": "<｜end▁of▁sentence｜>"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="add_bos_token"):
        _tokenizer_assets(bos_dir, vocab_size=261)


def test_bundled_notice_carries_mit_license() -> None:
    notice = _bundled_notice_bytes().decode("utf-8")
    assert "MIT License" in notice
    assert "DeepSeek-V4-Flash-0731" in notice


def test_build_rejects_custom_graph_transform(tmp_path: Path) -> None:
    from tensorrt_model_connect import BuildRequest

    from families.deepseek_v4.model import build as family_build

    req = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="deepseek_v4",
        task="text_continuation",
        precision="bf16",
        graph_transform=lambda net, cfg: None,
    )
    with pytest.raises(ValueError, match="graph_transform"):
        family_build(req, None)  # type: ignore[arg-type]


@pytest.mark.trt
def test_native_tokenizer_matches_tokenizers_library(tmp_path: Path) -> None:
    from tokenizers import Tokenizer

    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not build_dir:
        pytest.skip("TRTMC_NATIVE_BUILD_DIR not set")
    probe = Path(build_dir) / "test_deepseek_v4_tokenizer"
    if not probe.is_file():
        subprocess.run(
            ["cmake", "--build", build_dir, "--target", "test_deepseek_v4_tokenizer"],
            check=True,
            timeout=300,
        )
    tok_data = _minimal_tokenizer_json()
    # Add overlapping normalized vs non-normalized tokens: "<|RAW|>" (normalized=False) overlaps
    # with "X<|RAW|>Y" (normalized=True). HF extracts non-normalized first.
    next_id = max(t["id"] for t in tok_data["added_tokens"]) + 1
    tok_data["added_tokens"].extend(
        [
            {
                "id": next_id,
                "content": "<|RAW|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": next_id + 1,
                "content": "X<|RAW|>Y",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": False,
            },
        ]
    )
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_data), encoding="utf-8")
    prompts = [
        "abc 1234567 hello!",
        "中文测试 日本語テスト 2026",
        "<｜User｜>abc<｜end▁of▁sentence｜>xyz",
        "X<|RAW|>Y abc <|RAW|>",
    ]
    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(prompts), encoding="utf-8")

    out = subprocess.run(
        [str(probe), str(tok_path), str(prompts_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    native = json.loads(out.stdout)
    ref_tok = Tokenizer.from_file(str(tok_path))
    for prompt, item in zip(prompts, native, strict=True):
        ref_ids = ref_tok.encode(prompt, add_special_tokens=True).ids
        ref_decoded = ref_tok.decode(ref_ids, skip_special_tokens=True)
        assert item["ids"] == ref_ids
        assert item["decoded"] == ref_decoded

    # Verify direct-ID decoding across every sampleable token ID (including special/reserved IDs
    # and multi-byte UTF-8 sequences split across adjacent tokens).
    all_ids = [[tid] for tid in range(ref_tok.get_vocab_size())]
    utf8_pair = ref_tok.encode("中文", add_special_tokens=False).ids
    all_ids.append(utf8_pair)
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(all_ids), encoding="utf-8")
    dec_out = subprocess.run(
        [str(probe), str(tok_path), "--decode-ids", str(ids_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    native_dec = json.loads(dec_out.stdout)
    for seq, got in zip(all_ids, native_dec, strict=True):
        assert got == ref_tok.decode(seq, skip_special_tokens=True)
