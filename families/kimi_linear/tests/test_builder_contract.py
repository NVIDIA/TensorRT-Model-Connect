# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint admission failures must precede weight loading and compilation."""

import base64
import json

import pytest

from families.kimi_linear.model import _shard_path
from families.kimi_linear.tokenizer import export_tokenizer


@pytest.mark.parametrize(
    "name", ["../outside.safetensors", "/tmp/outside.safetensors", "a/../b", "a\\b"]
)
def test_index_cannot_escape_snapshot(tmp_path, name):
    with pytest.raises(ValueError, match="shard"):
        _shard_path(tmp_path, name)


def test_shard_links_are_limited_to_snapshot_or_hub_cache(tmp_path):
    snapshot = tmp_path / "models--example--checkpoint" / "snapshots" / ("a" * 40)
    blobs = snapshot.parent.parent / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    backing = blobs / "weights"
    backing.write_bytes(b"weights")
    shard = snapshot / "model.safetensors"
    shard.symlink_to(backing)
    assert _shard_path(snapshot, shard.name) == shard
    outside = tmp_path / "unrelated.safetensors"
    outside.write_bytes(b"unrelated")
    shard.unlink()
    shard.symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        _shard_path(snapshot, shard.name)


def test_truncated_rank_file_is_rejected_before_token_export(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 260}))
    (tmp_path / "tiktoken.model").write_text(base64.b64encode(b"a").decode() + " 0\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {str(i): {} for i in range(2, 260)},
            }
        )
    )
    # Contiguous ranks alone cannot establish coverage of the model's logits.
    with pytest.raises(ValueError, match="ID range"):
        export_tokenizer(tmp_path)
