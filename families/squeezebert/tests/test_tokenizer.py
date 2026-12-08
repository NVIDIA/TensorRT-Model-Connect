# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.squeezebert.config import Config
from families.squeezebert.tokenizer import SPECIALS, compile_tokenizer


@pytest.fixture
def reference_tokenizer():
    from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers, processors

    tokens = [
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "[PAD]",
        "ab",
        "cafe",
        "北",
        "京",
        "!",
        "—",
        "a",
        "##a",
        "b",
        "c",
    ]
    tokenizer = Tokenizer(models.WordPiece({token: idx for idx, token in enumerate(tokens)}))
    tokenizer.normalizer = normalizers.BertNormalizer()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.add_special_tokens(
        [
            AddedToken(token, special=True, normalized=False)
            for token in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
        ]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    config = Config(vocab_size=len(tokens), pad_token_id=4)
    return tokenizer, config


@pytest.mark.parametrize("field", ["lowercase", "special", "ids"])
def test_tokenizer_rejects_equivalent_values_of_the_wrong_type(
    tmp_path, reference_tokenizer, field
):
    tokenizer, config = reference_tokenizer
    data = json.loads(tokenizer.to_str())
    data["added_tokens"].sort(key=lambda entry: SPECIALS.index(entry["content"]))
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert compile_tokenizer(path, config)["vocab"]["[PAD]"] == config.pad_token_id
    if field == "lowercase":
        data["normalizer"]["lowercase"] = 1
    elif field == "special":
        data["added_tokens"][0]["special"] = 1
    else:
        data["post_processor"]["special_tokens"]["[CLS]"]["ids"] = [1.0]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="SqueezeBERT"):
        compile_tokenizer(path, config)


@pytest.mark.trt
def test_native_wordpiece_matches_reference(tmp_path, reference_tokenizer):
    tokenizer, config = reference_tokenizer
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    compiled = compile_tokenizer(path, config)
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert build_dir, "TRTMC_NATIVE_BUILD_DIR is required for the tokenizer consumer"
    executable = Path(build_dir) / "families/squeezebert/test_squeezebert_tokenizer"
    assert executable.is_file()

    texts = (
        "",
        "CAFÉ[MASK]北京!",
        "a[MASK]b[SEP]c",
        "a\u200db",
        "a\ue000b",
        "a\u0378b",
        "a\u0001b",
        "a\u00a0b",
        "a\u0301b",
        "a—b",
        "a" * 101,
    )
    samples = []
    for length in (2, 4, 8):
        tokenizer.enable_truncation(max_length=length)
        for text in texts:
            samples.append({"text": text, "length": length, "ids": tokenizer.encode(text).ids})
    subprocess.run(
        [str(executable), "--compare"],
        input=json.dumps(
            {
                "tokenizer": compiled,
                "vocab_size": config.vocab_size,
                "pad_id": config.pad_token_id,
                "samples": samples,
            }
        ),
        text=True,
        check=True,
        timeout=30,
    )
