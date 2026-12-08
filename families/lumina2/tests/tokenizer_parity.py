# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

from tokenizers import Tokenizer
from transformers import AutoTokenizer


def check_tokenizer(binary, path, prompt):
    reference = Tokenizer.from_file(str(path))
    pipeline_tokenizer = AutoTokenizer.from_pretrained(path.parent, local_files_only=True, use_fast=True)
    # Lumina2Pipeline sets this explicitly even when Gemma defaults to left padding.
    pipeline_tokenizer.padding_side = "right"
    prompts = [
        "", prompt, "a  dog", "中文， image\n\t", "foo<bos>bar", "<mask> <eos>",
        "Cafe\u0301 and café 😀 𒿰", "A ▁ a", "a\x00b", "long, repeated words " * 300,
    ]
    probes = [{"text": text, "limit": limit} for text in prompts for limit in (1, 9, 256)]
    result = subprocess.run(
        [str(binary), str(path)], input=json.dumps(probes), encoding="utf-8",
        capture_output=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    for probe, line in zip(probes, result.stdout.splitlines(), strict=True):
        limit = probe["limit"]
        expected = reference.encode(probe["text"]).ids[:limit]
        encoded = pipeline_tokenizer(probe["text"], padding="max_length", max_length=limit, truncation=True)
        actual = json.loads(line)
        assert actual["length"] == len(expected) == sum(encoded["attention_mask"]), probe
        assert actual["ids"] == expected + [0] * (limit - len(expected)), probe
        assert actual["ids"] == encoded["input_ids"], probe
