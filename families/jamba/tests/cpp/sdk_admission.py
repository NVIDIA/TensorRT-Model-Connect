# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public SDK consumers against the real Jamba plugin and a CPU decoder."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tensorrt_model_connect import BundleWriter


def write_bundle(root, capacity):
    bundle = root / f"jamba-{capacity}.bundle"
    writer = BundleWriter(bundle)
    writer.set_header(family="jamba", backend="jamba_test", task="text_continuation")
    writer.add_bytes("decoder.plan", bytes([capacity]))
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "vocab_size": 8,
            "max_sequence_length": capacity,
            "bos_token_id": 1,
            "eos_token_id": 6,
            "states": [
                {"input": "past_k_0", "output": "present_k_0", "shape": [capacity, 1]},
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
            "added_tokens": [{"id": 1, "content": "<bos>", "special": True}],
            "normalizer": {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            "pre_tokenizer": {"type": "ByteLevel"},
        },
    )
    writer.finish()

    return bundle


def check_sdk(client, root, bundle, sibling, requests, expected):
    path = root / "requests.json"
    path.write_text(json.dumps(requests))
    run = subprocess.run(
        [client, bundle, root, path, sibling],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    actual = json.loads(run.stdout)
    assert actual == expected, actual


def check_boundaries(client, root):
    # Each ideographic space takes three UTF-8 bytes and the normalizer collapses the run.
    boundary = "\u3000" * ((256 * 1024 - 1) // 3) + "a"
    assert len(boundary.encode("utf-8")) == 256 * 1024
    bundle = write_bundle(root, 24)
    small = write_bundle(root, 3)
    # Eight unmerged tokens plus a 16-token response use all 24 sequence slots.
    check_sdk(
        client,
        root,
        bundle,
        small,
        [
            {"prompt": boundary, "max_new_tokens": 0},
            {"prompt": "b" * 8, "max_new_tokens": 16},
            {"prompt": "a", "max_new_tokens": 23},
        ],
        [
            {"source_ids": [5, 4], "token_ids": [4] * 16, "text": "a" * 16},
            {"source_ids": [3] * 8, "token_ids": [3] * 16, "text": "b" * 16},
            {"source_ids": [4], "token_ids": [4] * 23, "text": "a" * 23},
        ],
    )
    for capacity, budget in ((2, 1), (3, 2), (8, 7), (128, 16)):
        profile = write_bundle(root, capacity)
        check_sdk(
            client,
            root,
            profile,
            bundle,
            [
                {"prompt": "", "prepared_ids": [1], "expected_default": budget},
                {"prompt": "a", "max_new_tokens": -1},
                {"prompt": "b", "max_new_tokens": 1},
            ],
            [
                {"source_ids": [], "token_ids": [1] * budget, "text": ""},
                {"source_ids": [4], "token_ids": [4] * budget, "text": "a" * budget},
                {"source_ids": [3], "token_ids": [3], "text": "b"},
            ],
        )


def check_worker(server, root):
    def invoke(bundle, requests):
        return subprocess.run(
            [server, "_serve-worker", bundle, "--runtime-root", root],
            input="".join(
                json.dumps({"id": str(i), "op": "generate", **request}) + "\n"
                for i, request in enumerate(requests)
            ),
            text=True,
            capture_output=True,
            timeout=20,
        )

    for capacity, budget in ((2, 1), (3, 2), (8, 7), (128, 16)):
        run = invoke(
            write_bundle(root, capacity),
            [
                {"prompt": ""},
                {"prompt": "a" * (capacity - budget + 1)},
                {"prompt": "a", "config": {"max_new_tokens": capacity}},
                {"prompt": "b" * (capacity - 1), "config": {"max_new_tokens": 1}},
                {"prompt": "a"},
            ],
        )
        assert run.returncode == 0, run.stderr
        ready, empty, too_long, too_many, exact, recovered = map(
            json.loads, run.stdout.splitlines()
        )
        assert ready["default_max_new_tokens"] == budget, ready
        assert empty["result"]["completion_tokens"] == budget and empty["result"]["text"] == ""
        for rejected in (too_long, too_many):
            assert rejected["error"]["type"] == "invalid_request_error", rejected
        assert exact["result"]["completion_tokens"] == 1 and exact["result"]["text"] == "b"
        assert recovered["result"]["text"] == "a" * budget

    one_slot = invoke(write_bundle(root, 1), [])
    assert one_slot.returncode != 0 and not one_slot.stdout.strip(), one_slot.stdout
    assert "at least two sequence slots" in one_slot.stderr, one_slot.stderr


def main():
    mode = sys.argv[1]
    family, backend, client = map(Path, sys.argv[2:])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "libtrtmc_model_jamba.so").symlink_to(family)
        (root / "libtrtmc_backend_jamba_test.so").symlink_to(backend)
        if mode == "worker":
            check_worker(client, root)
        else:
            check_boundaries(client, root)


if __name__ == "__main__":
    main()
