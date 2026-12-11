# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public SDK consumers against the real Jamba plugin and a CPU decoder."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tensorrt_model_connect import BundleWriter


def main():
    family, backend, client = map(Path, sys.argv[1:])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "libtrtmc_model_jamba.so").symlink_to(family)
        (root / "libtrtmc_backend_jamba_test.so").symlink_to(backend)
        bundle = root / "jamba.bundle"
        writer = BundleWriter(bundle)
        writer.set_header(family="jamba", backend="jamba_test", task="text_continuation")
        writer.add_bytes("decoder.plan", b"decoder")
        writer.add_json(
            "runtime.json",
            {
                "schema_version": 1,
                "vocab_size": 8,
                "max_sequence_length": 24,
                "bos_token_id": 1,
                "eos_token_id": 6,
                "states": [
                    {"input": "past_k_0", "output": "present_k_0", "shape": [24, 1]},
                    {"input": "past_ssm_0", "output": "present_ssm_0", "shape": [2, 1]},
                ],
            },
        )
        writer.add_json(
            "tokenizer.json",
            {
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "<unk>": 0,
                        "<bos>": 1,
                        "c": 2,
                        "b": 3,
                        "a": 4,
                        "Ġ": 5,
                        "<eos>": 6,
                        "d": 7,
                    },
                    "merges": [],
                },
                "normalizer": {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
                "pre_tokenizer": {"type": "ByteLevel"},
            },
        )
        writer.finish()

        # Each ideographic space takes three UTF-8 bytes and the normalizer collapses the run.
        boundary = "\u3000" * ((256 * 1024 - 1) // 3) + "a"
        assert len(boundary.encode("utf-8")) == 256 * 1024
        # Eight unmerged tokens plus a 16-token response use all 24 sequence slots.
        requests = [
            {"prompt": boundary, "max_new_tokens": 0},
            {"prompt": "b" * 8, "max_new_tokens": 16},
        ]
        path = root / "requests.json"
        path.write_text(json.dumps(requests))
        run = subprocess.run(
            [client, bundle, root, path], check=True, stdout=subprocess.PIPE, text=True, timeout=20
        )
        expected = [
            {"source_ids": [5, 4], "token_ids": [4] * 16, "text": "a" * 16},
            {"source_ids": [3] * 8, "token_ids": [3] * 16, "text": "b" * 16},
        ]
        actual = json.loads(run.stdout)
        assert actual == expected, actual


if __name__ == "__main__":
    main()
