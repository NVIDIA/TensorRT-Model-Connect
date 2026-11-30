# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host tokenization against the pinned Hugging Face tokenizer."""

import json
import os
from pathlib import Path
import subprocess

import pytest


def test_native_tokenizer_matches_pinned_reference():
    tokenizers = pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    manifest = json.loads(
        (Path(__file__).parent / "manifests/llava-next-mistral-7b.json").read_text()
    )
    try:
        directory = Path(
            hub.snapshot_download(
                repo_id=manifest["hf_id"],
                revision=manifest["hf_revision"],
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        pytest.skip("Pinned tokenizer is unavailable in the offline cache")

    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not build_dir:
        pytest.skip("Tokenizer parity requires the native input probe build")
    probe = Path(build_dir) / "test_llava_next_input_probe"
    subprocess.run(
        ["cmake", "--build", build_dir, "--parallel", "2", "--target", probe.name],
        check=True,
        timeout=600,
    )

    path = directory / "tokenizer.json"
    reference = tokenizers.Tokenizer.from_file(str(path))
    texts = [
        "",
        "What is shown?",
        "é  世界 🟣 𐍈",
        "   several spaces",
        "[INST] <image>Bonjour",
        "<image><image>cat",
        "x<odd-tag>y",
        "a<s>b</s>c",
        "ababaca " * 600,
    ]
    byte_ids = [reference.token_to_id(f"<0x{byte:02X}>") for byte in (0xC3, 0x41, 0xFF)]
    assert all(index is not None for index in byte_ids)
    decode_ids = [byte_ids, byte_ids[:2], [1, *byte_ids, 2]]
    result = subprocess.run(
        [str(probe)],
        input=json.dumps({"tokenizer": str(path), "texts": texts, "decode_ids": decode_ids}),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    output = json.loads(result.stdout)
    expected_ids = [reference.encode(text).ids for text in texts]
    assert output["encodings"] == [
        {"ids": ids, "text": reference.decode(ids, skip_special_tokens=True)}
        for ids in expected_ids
    ]
    assert output["decodings"] == [
        reference.decode(ids, skip_special_tokens=True) for ids in decode_ids
    ]
