# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply the pinned FlauBERT tokenizer before sending paired token-score requests."""

import argparse
import json
from pathlib import Path


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "tests/manifests/flaubert-base-uncased.json"
    manifest = json.loads(path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    )
    records = [
        {"id": case["name"], "request": {"token_ids": tokenizer(case["prompt"])["input_ids"]}}
        for case in manifest["testcases"][:args.count]
    ]
    print(json.dumps(records))
