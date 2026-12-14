# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

from families.zamba.config import read_config
from families.zamba.model import _check_tokenizer_layout, _single_sequence_tokenizer


REPO_ROOT = Path(__file__).resolve().parents[3]


def _cfg():
    return read_config(
        {
            "model_type": "zamba",
            "architectures": ["ZambaForCausalLM"],
            "vocab_size": 512,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "num_hidden_layers": 2,
            "layers_block_type": ["mamba", "hybrid"],
            "mamba_d_state": 4,
            "mamba_d_conv": 4,
            "mamba_expand": 2,
            "mamba_dt_rank": 2,
            "n_mamba_heads": 4,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_position_embeddings": 64,
        },
        requested_capacity=32,
    )


def _tokenizer() -> dict:
    meta = "\u2581"
    vocab: dict[str, int] = {"[PAD]": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    idx = 3
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = idx
        idx += 1
    for tok in (meta, "a", "b", "c", meta + "a", "ab", meta + "ab", "<0x6a>", "<0x+a>"):
        vocab[tok] = idx
        idx += 1
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "[PAD]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "<|im_start|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": meta},
                {"type": "Replace", "pattern": {"String": " "}, "content": meta},
            ],
        },
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                "<|im_start|>": {
                    "id": "<|im_start|>",
                    "ids": [1],
                    "tokens": ["<|im_start|>"],
                }
            },
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": meta}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [f"{meta} a", "a b", f"{meta}a b"],
        },
    }


def _tokenizer_binary(tmp_path: Path) -> Path:
    import shutil

    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if build_dir:
        binary = Path(build_dir) / "test_zamba_tokenizer"
        assert binary.is_file(), f"Missing native test_zamba_tokenizer binary: {binary}"
        return binary
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("c++ compiler not available and TRTMC_NATIVE_BUILD_DIR unset")
    probe = subprocess.run(
        [compiler, "-x", "c++", "-E", "-"],
        input="#include <nlohmann/json.hpp>\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("nlohmann/json.hpp not on system include path and TRTMC_NATIVE_BUILD_DIR unset")
    binary = tmp_path / "test_zamba_tokenizer"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        f"-I{REPO_ROOT}",
        str(REPO_ROOT / "families/zamba/tests/cpp/tokenizer_check.cpp"),
        str(REPO_ROOT / "families/zamba/runtime/tokenizer.cpp"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True, timeout=120)
    return binary


def test_accepts_valid_zamba_tokenizer_layout() -> None:
    _check_tokenizer_layout(_tokenizer(), _cfg())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda t: t.update(version="2.0"),
        lambda t: t.pop("truncation"),
        lambda t: t.pop("padding"),
        lambda t: t.pop("pre_tokenizer"),
        lambda t: t["model"].pop("dropout"),
        lambda t: t["normalizer"].update(extra=True),
        lambda t: t["decoder"].update(extra=True),
        lambda t: t.update(truncation={"max_length": 16}),
        lambda t: t.update(padding={"pad_id": 0}),
        lambda t: t.update(pre_tokenizer={"type": "ByteLevel"}),
        lambda t: t["model"].update(byte_fallback=False),
        lambda t: t["model"].update(merges=["a b", ["a", "b"]]),
        lambda t: t["post_processor"]["single"][1]["Sequence"].update(id="B"),
        lambda t: t["post_processor"]["single"][0]["SpecialToken"].pop("type_id"),
        lambda t: t["post_processor"]["single"][1]["Sequence"].update(type_id=-1),
        lambda t: t["post_processor"]["special_tokens"]["<|im_start|>"].update(tokens=["wrong"]),
        lambda t: t["model"].update(merges=["a b", "a b"]),
        lambda t: t["model"].update(merges=["b a"]),
        lambda t: t["model"]["vocab"].pop("<0xFF>"),
        lambda t: t["added_tokens"][0].update(lstrip=True),
        lambda t: t["added_tokens"].append(
            {
                "id": 999,
                "content": "<gap>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ),
        lambda t: t["post_processor"]["special_tokens"]["<|im_start|>"].update(ids=[2]),
    ],
)
def test_rejects_invalid_zamba_tokenizer_layout(mutation) -> None:
    candidate = copy.deepcopy(_tokenizer())
    mutation(candidate)
    with pytest.raises(ValueError):
        _check_tokenizer_layout(candidate, _cfg())


def test_native_tokenizer_matches_hf_tokenizers_on_fixture_and_all_ids(tmp_path: Path) -> None:
    from tokenizers import Tokenizer

    spec = _tokenizer()
    tok_json = json.dumps(spec, ensure_ascii=False)
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(tok_json, encoding="utf-8")
    hf_tok = Tokenizer.from_str(tok_json)
    vocab_size = hf_tok.get_vocab_size()

    encode_cases = [
        "",
        " ",
        "ab c",
        "  ab  c  ",
        "a<|im_end|>b",
        "a <|im_end|> b",
        "[PAD]ab<|im_start|>c",
        "Café 中文 🚀",
        "a\nb\tc",
    ]
    decode_cases = [[i] for i in range(vocab_size)] + [
        [],
        [1, 2, 0],
        [3 + 0x20, 3 + 0x41],
        [3 + 0xE4, 3 + 0xB8, 3 + 0xAD],
        [3 + 0x61, 3 + 0xE4, 3 + 0xB8],
        [3 + 0xE4, 3 + 0xB8, 3 + 0xAD, 3 + 0xFF],
    ]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "vocab_size": 512,
                "bos_token_id": 1,
                "encode": encode_cases,
                "decode": decode_cases,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    binary = _tokenizer_binary(tmp_path)
    out = subprocess.check_output(
        [str(binary), "--bridge", str(tok_path), str(cases_path)], text=True, timeout=60
    )
    res = json.loads(out)

    for text, got in zip(encode_cases, res["encode"], strict=True):
        exp_spec = hf_tok.encode(text, add_special_tokens=True).ids
        exp_no = hf_tok.encode(text, add_special_tokens=False).ids
        assert got["with_special"] == exp_spec
        assert got["without_special"] == exp_no
        assert got["decoded_skip"] == hf_tok.decode(exp_spec, skip_special_tokens=True)
        assert got["decoded_keep"] == hf_tok.decode(exp_spec, skip_special_tokens=False)

    for ids, got in zip(decode_cases, res["decode"], strict=True):
        assert got["skip"] == hf_tok.decode(ids, skip_special_tokens=True)
        assert got["keep"] == hf_tok.decode(ids, skip_special_tokens=False)


def test_canonical_tokenizer_preserves_single_sequence_encoding():
    from tokenizers import Tokenizer

    raw = _tokenizer()
    raw["padding"] = {
        "strategy": "BatchLongest",
        "direction": "Left",
        "pad_to_multiple_of": None,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "[PAD]",
    }
    raw["model"]["unk_token"] = "<unk>"
    single = _single_sequence_tokenizer(raw)
    _check_tokenizer_layout(single, _cfg())
    reference = Tokenizer.from_str(json.dumps(raw))
    candidate = Tokenizer.from_str(json.dumps(single))
    for text in ("abc", " abc ", "☃ Café", "ab<|im_end|>c", "a\x00b"):
        assert candidate.encode(text).ids == reference.encode(text).ids
    assert raw["padding"] is not None
    assert raw["model"]["unk_token"] == "<unk>"
