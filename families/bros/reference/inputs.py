# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BROS document-encoding inputs: 20 tokenized STS-B sentences paired with deterministic
normalized 2D word bounding boxes matching families/bros/tests/test_e2e.py."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import BertTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    tokenizer = BertTokenizer.from_pretrained(
        "naver-clova-ocr/bros-base-uncased", revision="0f0e83a58cde75af72e331e6a018cd5bc7ccab31"
    )
    path = hf_hub_download(
        "mteb/stsbenchmark-sts",
        "test.jsonl.gz",
        repo_type="dataset",
        revision="96943a16ea6a35129e253c659081cb59daf81b30",
    )
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if len(records) >= arguments.count:
                break
            words = str(json.loads(line)["sentence1"]).split()
            if not words:
                continue
            locations = []
            for i in range(len(words)):
                x0 = min(0.03 + (i % 6) * 0.15, 0.85)
                y0 = min(0.03 + (i // 6) * 0.12, 0.90)
                locations.append([x0, y0, min(x0 + 0.13, 1.0), min(y0 + 0.08, 1.0)])
            encoded = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128)
            boxes = [
                locations[word_id] if word_id is not None else [0.0, 0.0, 0.0, 0.0]
                for word_id in encoded.word_ids()
            ]
            records.append({
                "id": f"bros-stsb/{index}",
                "cluster": f"bros-stsb/{index}",
                "request": {
                    "token_ids": [int(v) for v in encoded["input_ids"]],
                    "boxes": boxes,
                },
            })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
