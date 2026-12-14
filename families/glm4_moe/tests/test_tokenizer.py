# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from families.glm4_moe.tokenizer import GLM4_MOE_SPLIT_REGEX, _byte_symbols, validate_tokenizer


@pytest.fixture
def byte_tokenizer():
    split = pre_tokenizers.Split(Regex(GLM4_MOE_SPLIT_REGEX), behavior="isolated")
    tokens = sorted(_byte_symbols())
    tokenizer = Tokenizer(models.BPE(dict(zip(tokens, range(len(tokens)), strict=True)), []))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [split, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tokenizer.decoder = decoders.ByteLevel()
    return json.loads(tokenizer.to_str())


def test_tokenizer_allows_special_and_non_special_added_tokens(byte_tokenizer):
    base_len = len(byte_tokenizer["model"]["vocab"])
    byte_tokenizer["added_tokens"] = [
        {
            "id": base_len,
            "content": "<|endoftext|>",
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        },
        {
            "id": base_len + 1,
            "content": "<think>",
            "special": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        },
    ]
    tokenizer = validate_tokenizer(json.dumps(byte_tokenizer))
    ids = tokenizer.encode("<|endoftext|><think>a").ids
    assert ids[:2] == [base_len, base_len + 1]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "<think>a"


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("normalizer",), {"type": "NFKC"}, "unnormalized"),
        (("model", "byte_fallback"), True, "ByteLevel BPE"),
        (("pre_tokenizer", "pretokenizers", 0, "pattern", "Regex"), r"\p{L}+", "isolated regex"),
        (("pre_tokenizer", "pretokenizers", 1, "use_regex"), True, "isolated regex"),
        (("decoder",), {"type": "WordPiece"}, "ByteLevel decoder"),
        (("decoder", "trim_offsets"), "true", "trim_offsets must be a boolean"),
        (("model", "vocab"), {"a": 0}, "all ByteLevel symbols"),
        (("model", "merges"), [["a", "a"]], "known vocabulary pairs"),
        (("added_tokens",), [{"special": "yes"}], "literal added tokens"),
        (("added_tokens",), [{"special": False, "lstrip": True}], "literal added tokens"),
    ],
)
def test_builder_rejects_tokenizer_layout_before_engine_build(byte_tokenizer, path, value, message):
    field = byte_tokenizer
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_tokenizer(json.dumps(byte_tokenizer))


def test_builder_rejects_empty_base_token(byte_tokenizer):
    vocabulary = byte_tokenizer["model"]["vocab"]
    vocabulary[""] = len(vocabulary)
    with pytest.raises(ValueError, match="base tokens must be nonempty"):
        validate_tokenizer(json.dumps(byte_tokenizer))


def test_builder_rejects_out_of_order_added_token_ids(byte_tokenizer):
    base = len(byte_tokenizer["model"]["vocab"])
    byte_tokenizer["added_tokens"] = [
        {
            "id": base + 1,
            "content": "<|b|>",
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        },
        {
            "id": base,
            "content": "<|a|>",
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        },
    ]
    with pytest.raises(ValueError, match="Tokenizer.from_str assignment order"):
        validate_tokenizer(json.dumps(byte_tokenizer))


@pytest.mark.trt
def test_glm4_moe_native_tokenizer_matches_the_pinned_snapshot():
    from huggingface_hub import snapshot_download

    from families.glm4_moe.tests.test_e2e import _MANIFEST

    model = Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )
    source = model / "tokenizer.json"
    reference = Tokenizer.from_file(str(source))
    binary = (
        Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "families/glm4_moe/test_glm4_moe_tokenizer"
    )
    queries = [
        "",
        "She'S here, I'm here, it's done; he'ſ gone.",
        "Digits 123456 ٤٢\r\n  more   spaces",
        "你好，世界。繁體字与简体字。👩‍🔬",
        "café e\u0301 \u212a \u017f ＡＺ",
        "[gMASK]<sop><|user|>\n喂<|assistant|><think>reasoning</think>",
        "上<|user|>海<tool_call>fn</tool_call><eop>[MASK] ",
        "x" * 4096,
    ]
    run = subprocess.run(
        [str(binary), str(source)],
        input=json.dumps(queries),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    for query, line in zip(queries, run.stdout.splitlines(), strict=True):
        native = json.loads(line)
        reference_ids = reference.encode(query).ids
        assert native["ids"] == reference_ids
        assert native["decoded"] == reference.decode(reference_ids, skip_special_tokens=True)

    # Verify native decode across every sampleable token ID plus multi-token UTF-8 sequences.
    vocab_size = reference.get_vocab_size(with_added_tokens=True)
    sequences = [[token_id] for token_id in range(vocab_size)]
    # Add multi-token byte-spanning UTF-8 and non-special added token boundary sequences.
    emoji_ids = reference.encode("👩‍🔬<think>你好</think><|user|>").ids
    sequences.append(emoji_ids)
    decode_run = subprocess.run(
        [str(binary), "--decode", str(source)],
        input=json.dumps(sequences),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    decoded_lines = decode_run.stdout.splitlines()
    assert len(decoded_lines) == len(sequences)
    for seq, line in zip(sequences, decoded_lines, strict=True):
        native_text = json.loads(line)
        ref_text = reference.decode(seq, skip_special_tokens=True)
        assert native_text == ref_text, (
            f"decode mismatch for {seq}: {native_text!r} != {ref_text!r}"
        )
