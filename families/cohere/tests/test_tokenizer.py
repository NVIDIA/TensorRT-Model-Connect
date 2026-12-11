# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers
from tokenizers.processors import TemplateProcessing

from families.cohere.tokenizer import _byte_symbols, validate_tokenizer


@pytest.fixture
def byte_tokenizer():
    tokens = sorted(_byte_symbols())
    tokenizer = Tokenizer(models.BPE(dict(zip(tokens, range(len(tokens)), strict=True)), []))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<BOS_TOKEN>", normalized=False)])
    tokenizer.post_processor = TemplateProcessing(
        single="<BOS_TOKEN> $A", special_tokens=[("<BOS_TOKEN>", len(tokens))]
    )
    return json.loads(tokenizer.to_str())


def test_tokenizer_accepts_the_command_r_layout(byte_tokenizer):
    tokenizer = validate_tokenizer(json.dumps(byte_tokenizer))
    vocab = byte_tokenizer["model"]["vocab"]
    assert tokenizer.encode("a1").ids == [256, vocab["a"], vocab["1"]]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("normalizer",), None, "NFC-normalized"),
        (("normalizer",), {"type": "NFKC"}, "NFC-normalized"),
        (("model", "byte_fallback"), True, "ByteLevel BPE"),
        (("model", "ignore_merges"), True, "ByteLevel BPE"),
        (("pre_tokenizer", "pretokenizers", 0, "individual_digits"), False, "individual Digits"),
        (("pre_tokenizer", "pretokenizers", 1, "use_regex"), False, "individual Digits"),
        (("decoder",), {"type": "WordPiece"}, "ByteLevel decoder"),
        (("model", "vocab"), {"a": 0}, "all ByteLevel symbols"),
        (("model", "merges"), [["a", "a"]], "known vocabulary pairs"),
        (("added_tokens", 0, "normalized"), True, "literal, unnormalized"),
        (("post_processor",), None, "prepend only <BOS_TOKEN>"),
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
    vocabulary[""] = len(vocabulary) + 1
    with pytest.raises(ValueError, match="base tokens must be nonempty"):
        validate_tokenizer(json.dumps(byte_tokenizer))


@pytest.mark.trt
def test_cohere_native_tokenizer_matches_the_pinned_snapshot():
    from huggingface_hub import snapshot_download

    from families.cohere.tests.test_e2e import _MANIFEST

    model = Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"],
            revision=_MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=["tokenizer.json"],
        )
    )
    source = model / "tokenizer.json"
    reference = Tokenizer.from_file(str(source))
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "families/cohere/test_cohere_tokenizer"
    queries = [
        "",
        "She'S here, I'm here, it's done; he'ſ gone.",
        "Digits 123456 ٤٢ Ⅻ ½ ²\r\n  more   spaces",
        "你好，世界。繁體字与简体字。👩‍🔬",
        "café é Å ſ ＡＺ 각",
        "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Hello<|END_OF_TURN_TOKEN|>",
        "a<BOS_TOKEN>b<PAD><|CHATBOT_TOKEN|> trailing ",
        "x\x0b(y a\u0085b c d　e\t\n\n  ",
        "def f(x):\n    return x ** 2  # it's 'quoted'\n",
        "Ünïcödé ДОБРЫЙ день, مرحبا 1,234.56",
        "x" * 4096,
    ]
    run = subprocess.run(
        [str(binary), str(source)],
        input=json.dumps(queries),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    # Decoded text may hold U+2028 or NEL, which str.splitlines() would also split on.
    for query, line in zip(queries, run.stdout.rstrip("\n").split("\n"), strict=True):
        native = json.loads(line)
        # The native encoder adds no template tokens; the runtime prepends BOS itself.
        reference_ids = reference.encode(query, add_special_tokens=False).ids
        assert native["ids"] == reference_ids, query
        assert native["decoded"] == reference.decode(reference_ids), query
