# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the family ByteLevel tokenizer with the checkpoint tokenizer."""

import json
import random
import subprocess

import pytest


def check_tokenizer(tokenizer_json, consumer, path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    prompts = [
        "The capital city of France is",
        "Tab\tword \r\n   next\n",
        "0123456789 ٣٣٣٥٥٥١",
        "  I'LL say cafe\u0301, naïve, 🇺🇸🙂  ",
        "中文 테스트 日本語 Ελληνικά हिन्दी",
        "a<|endoftext|>b|||PHONE_NUMBER|||<|extra_id_1|>",
        "<|fim_prefix|> <|fim_middle|><|fim_suffix|>",
        "one\x0btwo\x85three\u2028four\u3000five",
        "x'ſ x'K x'S \x0b\x85 z",
        "<|im_start|>" * 1200,
        "",
    ]
    rng = random.Random(0)
    alphabet = "aéλ日3٤🙂\n\r!\t' \u00a0\u0301"
    prompts.extend("".join(rng.choices(alphabet, k=48)) for _ in range(80))
    ids = [[index] for index in range(100352)]
    ids.extend(tokenizer.encode(text).ids for text in prompts)
    path.write_text(json.dumps({
        "prompts": prompts,
        "ids": ids,
        "invalid_utf8": [[0xF0, 0x9F, 0x98], [0xC0, 0xAF], [0xED, 0xA0, 0x80]],
    }), encoding="utf-8")
    output = subprocess.run(
        [str(consumer), str(tokenizer_json), str(path)], check=True, capture_output=True, text=True,
        timeout=60,
    )
    actual = json.loads(output.stdout)
    assert actual["prompts"] == [tokenizer.encode(text).ids for text in prompts]
    assert actual["ids"] == [tokenizer.decode(tokens, skip_special_tokens=True) for tokens in ids]


    # The native and reference tokenizers both require unsigned integer IDs.
    document = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    zero_token = next(token for token, index in document["model"]["vocab"].items() if index == 0)
    entry = json.dumps(zero_token, ensure_ascii=False) + ": 0,"
    encoded = json.dumps(document, ensure_ascii=False)
    assert encoded.count(entry) == 1
    signed_zero = path.with_name("signed-zero-tokenizer.json")
    signed_zero.write_text(encoded.replace(entry, entry[:-2] + "-0,", 1), encoding="utf-8")
    with pytest.raises(Exception, match="expected u32"):
        Tokenizer.from_file(str(signed_zero))
    rejected = subprocess.run(
        [str(consumer), str(signed_zero), str(path)], capture_output=True, text=True, timeout=60,
    )
    assert rejected.returncode != 0
    assert "FlexOlmo token ID outside model vocabulary" in rejected.stderr


    document["version"] = "2.0"
    unsupported_version = path.with_name("unsupported-version-tokenizer.json")
    unsupported_version.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(Exception, match="version"):
        Tokenizer.from_file(str(unsupported_version))
    rejected = subprocess.run(
        [str(consumer), str(unsupported_version), str(path)], capture_output=True, text=True, timeout=60,
    )
    assert rejected.returncode != 0
    assert "unsupported FlexOlmo tokenizer version" in rejected.stderr
