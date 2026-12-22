# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for staging external_files alongside nested checkpoint directories."""

from __future__ import annotations

import json
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata
from trtmc_benchmark.builder import _with_external_files


def test_with_external_files_mirrors_nested_directories_for_metadata_discovery(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    (snapshot / "embeddings").mkdir(parents=True)
    (snapshot / "config.json").write_text('{"model_type": "pocket_tts"}', encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "embeddings" / "alba.safetensors").write_bytes(b"voice")

    staged = tmp_path / "staged"
    staged.mkdir()
    # Simulate an older run that left a directory symlink for embeddings/.
    (staged / "embeddings").symlink_to(snapshot / "embeddings")
    (staged / "tokenizer.model").write_bytes(b"spm")

    manifest = tmp_path / "pocket-tts.json"
    manifest.write_text(
        json.dumps(
            {"external_files": [{"path": "tokenizer.model", "url": "https://example.invalid/t"}]}
        ),
        encoding="utf-8",
    )

    result = _with_external_files(manifest, snapshot, staged)
    assert result == staged
    assert not (staged / "embeddings").is_symlink()
    assert (staged / "embeddings").is_dir()
    metadata = load_model_metadata(staged)
    assert "embeddings/alba.safetensors" in metadata.files
    assert "tokenizer.model" in metadata.files
