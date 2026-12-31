# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned-checkpoint provenance shared by this family's validation paths."""

import json
import os
from pathlib import Path

from tensorrt_model_connect.provenance import checkpoint_identity


def manifest():
    return json.loads((Path(__file__).parent / "manifests/qwen3-next-bf16.json").read_text())


def checkpoint_variable(selected=None):
    """Environment override for the manifest's checkpoint (BF16 or FP8)."""
    quantized = selected is not None and selected.get("quantization") == "fp8"
    return "TRTMC_QWEN3_NEXT_FP8_CHECKPOINT" if quantized else "TRTMC_QWEN3_NEXT_CHECKPOINT"


def resolve_checkpoint(selected=None, *, local_files_only=True, allow_patterns=None):
    if path := os.environ.get(checkpoint_variable(selected)):
        return Path(path)
    from huggingface_hub import snapshot_download

    selected = manifest() if selected is None else selected
    return Path(
        snapshot_download(
            repo_id=selected["hf_id"],
            revision=selected["hf_revision"],
            local_files_only=local_files_only,
            allow_patterns=allow_patterns,
        )
    )


def local_checkpoint_or_skip(*, allow_patterns=None):
    from huggingface_hub.errors import LocalEntryNotFoundError
    import pytest

    try:
        root = resolve_checkpoint(allow_patterns=allow_patterns)
    except LocalEntryNotFoundError:
        pytest.skip("requires the pinned Qwen3-Coder-Next checkpoint in the local Hub cache")
    if os.environ.get("TRTMC_QWEN3_NEXT_CHECKPOINT"):
        return root
    if allow_patterns:
        if any(not any(path.is_file() for path in root.glob(pattern)) for pattern in allow_patterns):
            pytest.skip("the pinned Qwen3-Coder-Next cache lacks requested files")
    else:
        index = root / "model.safetensors.index.json"
        if not (root / "config.json").is_file() or not index.is_file():
            pytest.skip("the pinned Qwen3-Coder-Next cache lacks model metadata")
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(not (root / name).is_file() for name in shards):
            pytest.skip("the pinned Qwen3-Coder-Next cache lacks model weights")
    return root


def assert_pinned_checkpoint(directory, selected=None):
    selected = manifest() if selected is None else selected
    root = Path(directory).resolve()
    if root.parent.name == "snapshots":
        assert checkpoint_identity(root) == {
            "hf_id": selected["hf_id"], "revision": selected["hf_revision"],
        }, "Qwen3-Next validation requires the pinned checkpoint repository and revision"
        return
    for name in ("config.json", "model.safetensors.index.json",
                 *sorted(path.name for path in root.glob("*.safetensors"))):
        receipt = root / ".cache/huggingface/download" / (name + ".metadata")
        assert receipt.is_file(), f"Qwen3-Next checkpoint lacks a pinned receipt: {name}"
        lines = receipt.read_text().splitlines()
        assert lines and lines[0] == selected["hf_revision"], (
            f"Qwen3-Next checkpoint receipt has the wrong revision: {name}"
        )


def assert_bundle_checkpoint(info, selected):
    provenance = info.get("provenance")
    assert isinstance(provenance, dict), "prebuilt Qwen3-Next bundle lacks provenance"
    assert provenance.get("version") == 1, "unsupported Qwen3-Next bundle provenance version"
    assert provenance.get("checkpoint") == {
        "hf_id": selected["hf_id"], "revision": selected["hf_revision"],
    }, "prebuilt Qwen3-Next bundle checkpoint differs from the pinned reference"
