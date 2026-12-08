# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from families.glm4.tokenizer import _byte_symbols, validate_tokenizer


@pytest.fixture
def byte_tokenizer():
    split = pre_tokenizers.Split(Regex(r"\p{L}+"), behavior="isolated")
    tokens = sorted(_byte_symbols())
    tokenizer = Tokenizer(models.BPE(dict(zip(tokens, range(len(tokens)), strict=True)), []))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [split, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tokenizer.decoder = decoders.ByteLevel()
    return json.loads(tokenizer.to_str())


def test_tokenizer_allows_absent_ignore_merges(byte_tokenizer):
    byte_tokenizer["model"].pop("ignore_merges", None)
    tokenizer = validate_tokenizer(json.dumps(byte_tokenizer))
    assert tokenizer.encode("a").ids == [byte_tokenizer["model"]["vocab"]["a"]]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("normalizer",), {"type": "NFKC"}, "unnormalized"),
        (("model", "byte_fallback"), True, "ByteLevel BPE"),
        (("pre_tokenizer", "pretokenizers", 1, "use_regex"), True, "isolated regex"),
        (("decoder",), {"type": "WordPiece"}, "ByteLevel decoder"),
        (("model", "vocab"), {"a": 0}, "all ByteLevel symbols"),
        (("model", "merges"), [["a", "a"]], "known vocabulary pairs"),
        (("added_tokens",), [{"special": False}], "literal special"),
    ],
)
def test_builder_rejects_tokenizer_layout_before_engine_build(byte_tokenizer, path, value, message):
    field = byte_tokenizer
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_tokenizer(json.dumps(byte_tokenizer))


@pytest.mark.trt
def test_glm4_native_tokenizer_matches_the_pinned_snapshot():
    from huggingface_hub import snapshot_download

    from families.glm4.tests.test_e2e import _MANIFEST

    model = Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )
    source = model / "tokenizer.json"
    reference = Tokenizer.from_file(str(source))
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "families/glm4/test_glm4_tokenizer"
    queries = [
        "",
        "She'S here, I'm here, it's done; he'ſ gone.",
        "Digits 123456 ٤٢\r\n  more   spaces",
        "你好，世界。繁體字与简体字。👩‍🔬",
        "café e\u0301 \u212a \u017f ＡＺ",
        "[gMASK]<sop><|user|>\n喂<|assistant|>",
        "上<|user|>海<eop>[MASK] ",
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
        assert native["decoded"] == reference.decode(reference_ids)


def test_builder_rejects_empty_base_token(byte_tokenizer):
    vocabulary = byte_tokenizer["model"]["vocab"]
    vocabulary[""] = len(vocabulary)
    with pytest.raises(ValueError, match="base tokens must be nonempty"):
        validate_tokenizer(json.dumps(byte_tokenizer))
