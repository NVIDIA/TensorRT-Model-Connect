# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the family-owned native tokenizer to the checkpoint implementation."""

import json
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

from families.longt5.tokenizer import tokenizer_bytes


CORPUS = [
    "＜unk＞＜unk＞",
    "＜unk＞🛸",
    "🛸＜unk＞",
    "＜unk＞a＜unk＞",
    "<unk><unk>",
    "",
    "Some trees keep city streets cooler.",
    "ＡＢＣ ① ﬃ Café e\u0301.",
    "<extra_id_0>abc  </s> DEF <extra_id_99>",
    "🏁🏎️ a",
    "alpha\u2028beta\u3000delta\tphi\ngamma",
    "ab▁cd ▁▁  alone",
    "a\vwere\x00and",
    "Latin <unk> then 日本語",
    "\ufb03\u0301 and \u00aa\u0302",
    "\ufb03\u0301\u0302, \u2122\u0301 and \u2122\u0301\u0302",
]


def check_tokenizer(binary: Path, snapshot: Path, normalized: Path, inputs: list[str]) -> None:
    reference = Tokenizer.from_file(str(snapshot))
    normalized.write_bytes(tokenizer_bytes(snapshot))
    cases = [{"text": text} for text in [*CORPUS, *inputs]]
    cases.append({"text": "more than one token", "limit": 1})
    completed = subprocess.run(
        [str(binary), str(normalized)],
        input="\n".join(json.dumps(case) for case in cases) + "\n",
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(output) == len(cases)
    for case, native in zip(cases[:-1], output[:-1], strict=True):
        reference_ids = reference.encode(case["text"]).ids
        assert native["ids"] == reference_ids, repr(case["text"])
        assert native["text"] == reference.decode(reference_ids), repr(case["text"])
    assert "encoder capacity" in output[-1]["error"]
