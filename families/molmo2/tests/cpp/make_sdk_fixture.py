# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny CPU runtime bundle using real Molmo2 framing IDs and a synthetic byte vocabulary."""

from array import array
from pathlib import Path
import sys

from tensorrt_model_connect.bundle_writer import BundleWriter


def tokenizer():
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    missing = [i for i in range(256) if i not in direct]
    vocab = {chr(i): i for i in direct}
    vocab.update({chr(256 + j): i for j, i in enumerate(missing)})
    images = [
        "<im_start>",
        "<im_end>",
        "<im_patch>",
        "<im_col>",
        "<low_res_im_start>",
        "<|image|>",
        "<im_low>",
        "<frame_start>",
        "<frame_end>",
        "<|video|>",
    ]
    special = [
        ("<shadow-patch-alias>", 151938),
        ("<|im_start|>", 151644),
        ("<|im_end|>", 151645),
        *((s, 151936 + i) for i, s in enumerate(images)),
    ]
    return {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {
                "id": i,
                "content": s,
                "special": True,
                "normalized": False,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
            }
            for s, i in special
        ],
    }


if __name__ == "__main__":
    config = {
        "num_layers": 1,
        "hidden_size": 2,
        "kv_dim": 2,
        "max_sequence_length": 2048,
        "vocab_size": 128,
        "embedding_rows": 151946,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "precision": "bf16",
        "max_crops": 8,
        "decoder_profiles": 2,
    }
    writer = BundleWriter(Path(sys.argv[1]))
    writer.set_header(family="molmo2", task="images_text_to_text", backend="test")
    writer.add_json("runtime.json", config)
    writer.add_json("tokenizer.json", tokenizer())
    writer.add_bytes(
        "embedding.f32",
        array(
            "f",
            (
                float(i)
                for i in range(config["embedding_rows"])
                for _ in range(config["hidden_size"])
            ),
        ).tobytes(),
    )
    writer.add_bytes("engine.plan", b"decoder")
    writer.add_bytes("vision.plan", b"vision")
    writer.finish()
