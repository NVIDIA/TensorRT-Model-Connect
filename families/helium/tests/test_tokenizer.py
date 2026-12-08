# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

from families.helium.tokenizer import tokenizer_asset


def run_native(executable, asset, request):
    run = subprocess.run(
        [str(executable), str(asset)],
        input=json.dumps(request, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return run


def assert_tokenizer_parity(executable, tokenizer_path, tmp_path):
    from tokenizers import Tokenizer

    payload = tokenizer_path.read_bytes()
    reference = Tokenizer.from_str(payload.decode("utf-8"))
    asset = tmp_path / "native_tokenizer.json"
    asset.write_text(json.dumps(tokenizer_asset(payload, reference.get_vocab_size())))
    inputs = [
        "",
        "Hello, world!",
        "Paris\n\nRome\n",
        "  Bonjour, élève!",
        "x</s> </s>x (</s>)",
        "<|im_start|> rôle <|im_end|>",
        "𝄞𐍈 A\x00B ▁Paris",
        "¿Qué tal? Português, Deutsch e italiano.",
        "é\u0301</s> _</s> 𐐀</s>",
    ]
    all_ids = [[i] for i in range(reference.get_vocab_size())]
    all_ids.extend([[106 + x for x in run] for run in ([0x61, 0xFF], [0xC3, 0xA9], [0xFF, 0x80])])
    data = {
        "vocab_size": reference.get_vocab_size(),
        "budget": 4096,
        "text": inputs,
        "ids": all_ids,
    }
    run = run_native(executable, asset, data)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["encoded"] == [reference.encode(text).ids for text in inputs]
    assert result["decoded"] == reference.decode_batch(all_ids)
    rejected = run_native(
        executable, asset, data | {"budget": 2, "text": ["Paris\nRome"], "ids": []}
    )
    assert rejected.returncode == 1
    assert "token budget" in rejected.stderr
