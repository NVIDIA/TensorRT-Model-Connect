# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make a tiny Laya bundle for CPU testing with a recording backend."""

from pathlib import Path
import sys

from tensorrt_model_connect.bundle_writer import BundleWriter


def write(path, **overrides):
    writer = BundleWriter(path)
    writer.set_header(family="laya", backend="test", task="decision_record_to_scored_answers")
    writer.add_json(
        "runtime.json",
        {
            "precision": "bf16",
            "max_batch_size": 2,
            "max_options": 4,
            "num_actions": 2,
            "max_len": 128,
            "head_max_len": 60,
            "pad_token_id": 0,
            "mask_token_id": 1,
            "cls_token_id": 2,
            "sep_token_id": 3,
            **overrides,
        },
    )
    vocab = {
        s: i for i, s in enumerate(["[PAD]", "[MASK]", "[CLS]", "[SEP]", *map(chr, range(32, 127))])
    }
    writer.add_json(
        "tokenizer.json",
        {
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": 1, "content": "[MASK]", "special": True}],
        },
    )
    writer.add_bytes("model.plan", b"fixture")
    writer.finish()


if __name__ == "__main__":
    regular, boundary, fractional, boolean, huge, negative = map(Path, sys.argv[1:])
    write(regular)
    write(boundary, max_batch_size=2**31 - 1, max_options=2**31 - 1, num_actions=2**31 - 1)
    write(fractional, max_batch_size=1.5)
    write(boolean, max_options=True)
    write(huge, num_actions=2**64 - 1)
    write(negative, max_batch_size=-1)
