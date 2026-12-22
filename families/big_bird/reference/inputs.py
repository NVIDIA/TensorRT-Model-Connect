# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BigBird masked-position inputs: tokenized STS-B sentences with one masked token each,
aligned to BigBird's 64-token block size."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        "google/bigbird-roberta-base", revision="5a145f7852cba9bd431386a58137bf8a29903b90"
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
            sentence = str(json.loads(line)["sentence1"])
            ids = tokenizer(sentence, truncation=True, max_length=62)["input_ids"]
            if len(ids) < 5:
                continue
            mask_pos = len(ids) // 2
            ids[mask_pos] = int(tokenizer.mask_token_id)
            padded = ids + [int(tokenizer.pad_token_id)] * (64 - len(ids))
            mask = [1] * len(ids) + [0] * (64 - len(ids))
            records.append({
                "id": f"bigbird-stsb/{index}",
                "cluster": f"bigbird-stsb/{index}",
                "request": {
                    "token_ids": padded,
                    "attention_mask": mask,
                    "segment_ids": [0] * 64,
                    "blocked_attention": [0] * (64 * 64),
                    "prediction_positions": [mask_pos],
                },
            })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
