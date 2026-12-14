# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

from families.nanbeige.config import read_config
from families.nanbeige.model import _check_tokenizer_layout


REPO_ROOT = Path(__file__).resolve().parents[3]


def _cfg():
    return read_config(
        {
            "model_type": "nanbeige",
            "architectures": ["NanbeigeForCausalLM"],
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 1,
            "num_loops": 2,
            "vocab_size": 512,
            "max_position_embeddings": 64,
            "bos_token_id": 266,
            "eos_token_id": 267,
            "tie_word_embeddings": True,
        },
        64,
    )


def _tokenizer() -> dict:
    meta = "\u2581"
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    next_id = 3
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = next_id
        next_id += 1
    for tok in (meta, "a", "b", "c", f"{meta}a", "ab", f"{meta}ab"):
        vocab[tok] = next_id
        next_id += 1
    assert next_id == 266
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": True,
            },
            {
                "id": 1,
                "content": "<s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": True,
            },
            {
                "id": 2,
                "content": "</s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": True,
            },
            {
                "id": 266,
                "content": "<|im_start|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 267,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 268,
                "content": "<think>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": False,
            },
            {
                "id": 269,
                "content": "</think>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": False,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": meta,
            "prepend_scheme": "first",
            "split": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                "<|im_start|>": {
                    "id": "<|im_start|>",
                    "ids": [266],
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
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [[meta, "a"], ["a", "b"], [f"{meta}a", "b"]],
        },
    }


def _tokenizer_binary(tmp_path: Path) -> Path:
    import shutil

    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if build_dir:
        binary = Path(build_dir).resolve() / "test_nanbeige_tokenizer"
        assert binary.is_file(), f"Missing native test_nanbeige_tokenizer binary: {binary}"
        return binary
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("c++ compiler not available and TRTMC_NATIVE_BUILD_DIR unset")
    probe = subprocess.run(
        [compiler, "-x", "c++", "-E", "-"],
        input="#include <nlohmann/json.hpp>\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("nlohmann/json.hpp not on system include path and TRTMC_NATIVE_BUILD_DIR unset")
    binary = tmp_path / "test_nanbeige_tokenizer"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        f"-I{REPO_ROOT}",
        str(REPO_ROOT / "families/nanbeige/tests/cpp/tokenizer_check.cpp"),
        str(REPO_ROOT / "families/nanbeige/runtime/tokenizer.cpp"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True, timeout=120)
    return binary


def test_accepts_valid_nanbeige_tokenizer_layout() -> None:
    _check_tokenizer_layout(_tokenizer(), _cfg())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda t: t.update(version="2.0"),
        lambda t: t.pop("truncation"),
        lambda t: t.pop("padding"),
        lambda t: t.pop("normalizer"),
        lambda t: t.update(normalizer={"type": "NFC"}),
        lambda t: t["pre_tokenizer"].update(prepend_scheme="always"),
        lambda t: t["pre_tokenizer"].update(split=True),
        lambda t: t["decoder"].update(extra=True),
        lambda t: t["model"].update(byte_fallback=False),
        lambda t: t["model"].update(fuse_unk="yes"),
        lambda t: t["model"].update(unk_token="<missing>"),
        lambda t: t["model"].update(unk_token=""),
        lambda t: t["model"].update(merges=["a b", ["a", "b"]]),
        lambda t: t["model"].update(merges=[["a", "b"], ["a", "b"]]),
        lambda t: t["model"].update(merges=[["b", "a"]]),
        lambda t: t["model"]["vocab"].pop("<0xFF>"),
        lambda t: t["added_tokens"][0].update(lstrip=True),
        lambda t: t["added_tokens"][0].update(normalized="yes"),
        lambda t: t["post_processor"]["single"][0]["SpecialToken"].update(type_id=2**32),
        lambda t: t["post_processor"]["single"][1]["Sequence"].update(id="B"),
        lambda t: t["post_processor"]["single"][1]["Sequence"].update(type_id=2**32),
        lambda t: t["post_processor"]["special_tokens"]["<|im_start|>"].pop("id"),
        lambda t: t["post_processor"]["special_tokens"]["<|im_start|>"].update(ids=[1]),
    ],
)
def test_rejects_invalid_nanbeige_tokenizer_layout(mutation) -> None:
    raw = copy.deepcopy(_tokenizer())
    mutation(raw)
    with pytest.raises(ValueError):
        _check_tokenizer_layout(raw, _cfg())


def test_template_schema_rejections_match_hf_tokenizers() -> None:
    from tokenizers import Tokenizer as HfTokenizer

    for mutation in (
        lambda t: t["post_processor"]["single"][0]["SpecialToken"].update(type_id=2**32),
        lambda t: t["post_processor"]["pair"][0]["SpecialToken"].update(type_id=2**32),
        lambda t: t["post_processor"]["special_tokens"]["<|im_start|>"].pop("id"),
        lambda t: t["post_processor"]["special_tokens"].update(
            {"<extra>": {"ids": [1], "tokens": ["<extra>"]}}
        ),
    ):
        raw = copy.deepcopy(_tokenizer())
        mutation(raw)
        with pytest.raises(ValueError):
            _check_tokenizer_layout(raw, _cfg())
        with pytest.raises(Exception):
            HfTokenizer.from_str(json.dumps(raw))


def test_cpp_tokenizer_handles_equal_model_and_tokenizer_vocab(tmp_path: Path) -> None:
    from tokenizers import Tokenizer as HfTokenizer

    binary = _tokenizer_binary(tmp_path)
    spec = _tokenizer()
    tok_path = tmp_path / "equal_vocab_tokenizer.json"
    tok_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    hf = HfTokenizer.from_file(str(tok_path))
    equal_vocab = hf.get_vocab_size()
    cases_path = tmp_path / "equal_cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "vocab_size": equal_vocab,
                "bos_token_id": 266,
                "encode": ["ab<think>c</think>"],
                "decode": [[i] for i in range(equal_vocab)],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(binary), "--bridge", str(tok_path), str(cases_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    got = json.loads(run.stdout.strip().split("\n")[-1])
    assert (
        got["encode"][0]["with_special"]
        == hf.encode("ab<think>c</think>", add_special_tokens=True).ids
    )
    assert [d["skip"] for d in got["decode"]] == hf.decode_batch(
        [[i] for i in range(equal_vocab)], skip_special_tokens=True
    )


def test_cpp_tokenizer_matches_hf_tokenizers(tmp_path: Path) -> None:
    from tokenizers import Tokenizer as HfTokenizer

    binary = _tokenizer_binary(tmp_path)
    subprocess.run([str(binary)], check=True, timeout=60)

    spec = _tokenizer()
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    hf = HfTokenizer.from_file(str(tok_path))

    prompts = [
        "",
        " ",
        "ab",
        " ab",
        "\u2581ab",
        "ab c",
        "ab<think>ab</think>c",
        "ab <think> ab </think> c",
        "<|im_start|>ab<|im_end|>c",
        "a\nb\tc",
        "🚀🔥",
    ]
    decode_cases = [
        [],
        [266, 265],
        [266, 268, 264, 269, 262],
        [3 + 0xF0, 3 + 0x9F, 3 + 0x9A, 3 + 0x80],
        [3 + 0xFF, 3 + 0xFE],
        [270, 511],
    ]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "vocab_size": 512,
                "bos_token_id": 266,
                "encode": prompts,
                "decode": decode_cases,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(binary), "--bridge", str(tok_path), str(cases_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    got = json.loads(run.stdout.strip().split("\n")[-1])
    for text, entry in zip(prompts, got["encode"], strict=True):
        assert entry["with_special"] == hf.encode(text, add_special_tokens=True).ids
        assert entry["without_special"] == hf.encode(text, add_special_tokens=False).ids
    for ids, entry in zip(decode_cases, got["decode"], strict=True):
        assert entry["skip"] == hf.decode(ids, skip_special_tokens=True)
        assert entry["keep"] == hf.decode(ids, skip_special_tokens=False)


def test_cpp_tokenizer_normalized_precedence_matches_hf(tmp_path: Path) -> None:
    from tokenizers import Tokenizer as HfTokenizer

    binary = _tokenizer_binary(tmp_path)
    spec = copy.deepcopy(_tokenizer())
    spec["added_tokens"].extend(
        [
            {
                "id": 270,
                "content": "abc",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": False,
            },
            {
                "id": 271,
                "content": "bc",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
        ]
    )
    tok_path = tmp_path / "overlap_tokenizer.json"
    tok_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    hf = HfTokenizer.from_file(str(tok_path))

    prompts = ["abc", "xabc", "abbc", "bcabc", "<|im_start|>abc"]
    cases_path = tmp_path / "overlap_cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "vocab_size": 512,
                "bos_token_id": 266,
                "encode": prompts,
                "decode": [[270, 271]],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(binary), "--bridge", str(tok_path), str(cases_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    got = json.loads(run.stdout.strip().split("\n")[-1])
    for text, entry in zip(prompts, got["encode"], strict=True):
        assert entry["with_special"] == hf.encode(text, add_special_tokens=True).ids
        assert entry["without_special"] == hf.encode(text, add_special_tokens=False).ids


def test_tokenizer_binary_resolves_relative_build_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = tmp_path / "test_nanbeige_tokenizer"
    fake.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", ".")
    resolved = _tokenizer_binary(tmp_path)
    assert resolved.is_absolute()
    assert resolved == fake.resolve()


def test_cpp_tokenizer_signed_byte_spellings_match_hf(tmp_path: Path) -> None:
    from tokenizers import Tokenizer as HfTokenizer

    binary = _tokenizer_binary(tmp_path)
    spec = copy.deepcopy(_tokenizer())
    spec["added_tokens"].extend(
        [
            {
                "id": 270,
                "content": "<0x+A>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": 271,
                "content": "<0x0a>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": 272,
                "content": "<0x-A>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
            {
                "id": 273,
                "content": "<0x+0>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            },
        ]
    )
    tok_path = tmp_path / "signed_byte_tokenizer.json"
    tok_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    hf = HfTokenizer.from_file(str(tok_path))

    decode_cases = [[3 + 0x0A], [270], [271], [272], [273], [270, 260, 272]]
    cases_path = tmp_path / "signed_byte_cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "vocab_size": 512,
                "bos_token_id": 266,
                "encode": [],
                "decode": decode_cases,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(binary), "--bridge", str(tok_path), str(cases_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    got = json.loads(run.stdout.strip().split("\n")[-1])
    for ids, entry in zip(decode_cases, got["decode"], strict=True):
        assert entry["skip"] == hf.decode(ids, skip_special_tokens=True)
        assert entry["keep"] == hf.decode(ids, skip_special_tokens=False)
