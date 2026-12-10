# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-check native prompt preprocessing with the pinned Diffusers/HF tokenizer."""

import json
import subprocess

from families.anyflow.model_config import TEXT_TOKENS
from families.anyflow.prompt_tables import prompt_tables


def verify_prompt_parity(runner, checkpoint, temporary_directory):
    from diffusers.pipelines.anyflow.pipeline_anyflow import prompt_clean
    from transformers import T5TokenizerFast

    tokenizer = T5TokenizerFast.from_pretrained(checkpoint / "tokenizer", local_files_only=True)
    prompts = (
        "The dog’s ball is on a café table.",
        "Café, cafe\u0301, ＦＵＬＬＷＩＤＴＨ, and the ﬁrst dog.",
        "<s> P&eacute;rez &copy; and &#x80;",
        "Nested &amp;amp;amp;amp;amp;amp; and &#x110000;",
        "hello <pad> world <extra_id_42> </s>",
        "The white boat is on the water. " * 95,
        "A red rubber ball is rolling from the left side of a light wooden tabletop toward the right.",
        "A white sailboat glides across a calm blue lake with green mountains in the background.",
    )
    tables = temporary_directory / "prompt_tables.json"
    tables.write_text(json.dumps(prompt_tables(), ensure_ascii=True), encoding="utf-8")
    result = subprocess.run(
        [str(runner), str(checkpoint / "tokenizer/spiece.model"), str(tables)],
        input="".join(json.dumps(text, ensure_ascii=True) + "\n" for text in prompts),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    native = [json.loads(line) for line in result.stdout.splitlines()]
    expected = []
    for prompt in prompts:
        cleaned = prompt_clean(prompt)
        ids = tokenizer(cleaned, max_length=TEXT_TOKENS, truncation=True, add_special_tokens=True)[
            "input_ids"
        ]
        expected.append({"clean": cleaned, "ids": ids})
    assert len(native) == len(expected)
    for i, (actual, target) in enumerate(zip(native, expected, strict=True)):
        assert actual == target, f"AnyFlow prompt parity case {i}: {actual!r} != {target!r}"
