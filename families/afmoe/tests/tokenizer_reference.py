# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native tokenization against the checkpoint's Hugging Face tokenizer."""

import json
import subprocess
import tempfile
from pathlib import Path


PROMPTS = [
    "৶ν",
    "",
    "The largest planet in our solar system is",
    "Lab ID: 1234567; １２３４５６; ١٢٣٤٥٦٧",
    "你好世界こんにちは空 한국 한글 ไทยลาว ខ្មែរ မြန်မာ",
    "e\u0301 é😀 ‼️ \r\n  hello\t ",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    "A" + "927511" * 350 + "Z",
    "／ Hello＜ A\x00B\u0085z\u00a0w",
    "x\u2028y",
]


def assert_native_tokenizer(probe: Path, path: Path, prompts: list[str]) -> None:
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(str(path))
    decoded_ids = [[token] for token in range(reference.get_vocab_size())]
    result = subprocess.run(
        [probe, path],
        input="".join(json.dumps(prompt) + "\n" for prompt in [*prompts, decoded_ids]),
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in result.stdout.rstrip("\n").split("\n")]
    assert len(rows) == len(prompts) + 1
    decoded = rows.pop()
    assert decoded == reference.decode_batch(decoded_ids)
    for prompt, row in zip(prompts, rows, strict=True):
        expected_ids = reference.encode(prompt).ids
        assert row["ids"] == expected_ids, repr(prompt[:90])
        assert row["text"] == reference.decode(expected_ids), repr(prompt[:90])

    for malformed in (b"\xc3", b"\xc0\xaf", b"\x80"):
        invalid = subprocess.run(
            [probe, path, "--raw"], input=malformed, capture_output=True, check=False, timeout=60
        )
        assert invalid.returncode == 1
        assert b"prompt must be valid UTF-8" in invalid.stderr

    with tempfile.TemporaryDirectory() as directory:
        malformed = Path(directory) / "tokenizer.json"
        malformed.write_bytes(path.read_bytes() + b"\0trailing")
        invalid = subprocess.run([probe, malformed], input=b"", capture_output=True, timeout=60)
        assert invalid.returncode == 1
        assert b"contains a NUL byte" in invalid.stderr


if __name__ == "__main__":
    import sys

    assert_native_tokenizer(Path(sys.argv[1]), Path(sys.argv[2]), PROMPTS)
    print(f"{len(PROMPTS)} pinned tokenizer parity cases passed")
