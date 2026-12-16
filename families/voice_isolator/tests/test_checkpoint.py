# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import struct
from pathlib import Path

import pytest

from families.voice_isolator.tests import checkpoint, test_e2e
from families.voice_isolator.tests.checkpoint import resolve_checkpoint


MANIFEST = {
    "hf_id": "inworld/voice-isolator",
    "hf_revision": "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
}
CHECKPOINT_CONFIG = {"safetensors_file": "denoiser.safetensors", "metadata_key": "config"}


def test_local_checkpoint_override_is_not_reported_as_pinned():
    root, revision = resolve_checkpoint(MANIFEST, Path("custom-checkpoint"), None)

    assert root == Path("custom-checkpoint")
    assert revision is None


def test_managed_staged_checkpoint_beats_external_files_directory(tmp_path, monkeypatch):
    staged_root = tmp_path / "pinned"
    staged_root.mkdir()
    (staged_root / "config.json").write_text("{}")
    external_root = tmp_path / "external"
    external_root.mkdir()
    (external_root / "config.json").write_text("{}")
    staged = [
        {
            "family": "voice_isolator",
            "repo_id": MANIFEST["hf_id"],
            "requested_revision": MANIFEST["hf_revision"],
            "resolved_revision": MANIFEST["hf_revision"],
            "path": str(staged_root),
        }
    ]
    monkeypatch.setenv("TRTMC_VOICE_ISOLATOR_MODEL_DIR", str(external_root))
    monkeypatch.setenv("TRTMC_GPU_STAGED_CHECKPOINTS", json.dumps(staged))

    root, revision = test_e2e.checkpoint(tmp_path / "overlays")

    assert root == staged_root
    assert revision == MANIFEST["hf_revision"]


def test_managed_staging_does_not_fall_back_to_external_files_directory(tmp_path, monkeypatch):
    external_root = tmp_path / "external"
    external_root.mkdir()
    (external_root / "config.json").write_text("{}")
    monkeypatch.setenv("TRTMC_VOICE_ISOLATOR_MODEL_DIR", str(external_root))
    monkeypatch.setenv("TRTMC_GPU_STAGED_CHECKPOINTS", "[]")

    with pytest.raises(ValueError, match="pinned Voice Isolator checkpoint was not staged"):
        test_e2e.checkpoint(tmp_path / "overlays")


def test_unmanaged_local_checkpoint_override_remains_supported(tmp_path, monkeypatch):
    external_root = tmp_path / "external"
    external_root.mkdir()
    (external_root / "config.json").write_text("{}")
    monkeypatch.setenv("TRTMC_VOICE_ISOLATOR_MODEL_DIR", str(external_root))
    monkeypatch.delenv("TRTMC_GPU_STAGED_CHECKPOINTS", raising=False)

    root, revision = test_e2e.checkpoint(tmp_path / "overlays")

    assert root == external_root
    assert revision is None


def test_hugging_face_resolution_records_the_requested_immutable_revision():
    calls = []

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return Path("hf-cache/snapshots/pinned")

    root, revision = resolve_checkpoint(MANIFEST, None, download)

    assert root == Path("hf-cache/snapshots/pinned")
    assert revision == MANIFEST["hf_revision"]
    assert calls == [
        (
            (MANIFEST["hf_id"],),
            {"revision": MANIFEST["hf_revision"], "local_files_only": True},
        )
    ]


def test_staged_checkpoint_resolution_uses_the_prepared_exact_revision(tmp_path):
    path = tmp_path / "overlay"
    path.mkdir()
    staged = [
        {
            "family": "voice_isolator",
            "repo_id": MANIFEST["hf_id"],
            "requested_revision": MANIFEST["hf_revision"],
            "resolved_revision": MANIFEST["hf_revision"],
            "path": str(path),
        }
    ]

    root, revision = resolve_checkpoint(MANIFEST, None, None, staged)

    assert root == path
    assert revision == MANIFEST["hf_revision"]


def test_resolve_checkpoint_applies_family_owned_embedded_config(tmp_path):
    snapshot = tmp_path / "local-checkpoint"
    snapshot.mkdir()
    config = {"architectures": ["VoiceIsolator"]}
    header = json.dumps(
        {
            "__metadata__": {"config": json.dumps(config)},
            "weight": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
    ).encode()
    source = snapshot / "denoiser.safetensors"
    source.write_bytes(struct.pack("<Q", len(header)) + header)

    root, revision = resolve_checkpoint(
        {**MANIFEST, "checkpoint_config": CHECKPOINT_CONFIG},
        snapshot,
        None,
        overlay_root=tmp_path / "overlays",
    )

    assert revision is None
    assert json.loads((root / "config.json").read_text()) == config
    assert (root / "denoiser.safetensors").read_bytes() == source.read_bytes()


def test_embedded_config_materialization_is_family_owned(tmp_path):
    repository_cache = tmp_path / "models--inworld--voice-isolator"
    snapshot = repository_cache / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    config = {"architectures": ["VoiceIsolator"]}
    header = json.dumps(
        {
            "__metadata__": {"config": json.dumps(config)},
            "weight": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
    ).encode()
    blob = snapshot / "denoiser.safetensors"
    blob.write_bytes(struct.pack("<Q", len(header)) + header)

    overlay = checkpoint.materialize_checkpoint_config(
        snapshot,
        CHECKPOINT_CONFIG,
        tmp_path / "overlays",
        pinned_cache=True,
    )

    assert json.loads((overlay / "config.json").read_text()) == config
    assert (overlay / "denoiser.safetensors").read_bytes() == blob.read_bytes()
    assert not (snapshot / "config.json").exists()


def test_embedded_config_materialization_rejects_symlink_outside_snapshot_cache(tmp_path):
    repository_cache = tmp_path / "models--inworld--voice-isolator"
    snapshot = repository_cache / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    external = tmp_path / "external.safetensors"
    external.write_bytes(b"untrusted")
    try:
        (snapshot / "denoiser.safetensors").symlink_to(external)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows does not permit symlinks for this test")
        raise

    try:
        checkpoint.materialize_checkpoint_config(
            snapshot,
            CHECKPOINT_CONFIG,
            tmp_path / "overlays",
            pinned_cache=True,
        )
    except ValueError as error:
        assert "outside the pinned snapshot cache" in str(error)
    else:
        raise AssertionError("external checkpoint symlink was accepted")


def test_embedded_config_materialization_accepts_hugging_face_blob_symlink(tmp_path):
    repository_cache = tmp_path / "models--inworld--voice-isolator"
    snapshot = repository_cache / "snapshots" / ("a" * 40)
    blobs = repository_cache / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    config = {"architectures": ["VoiceIsolator"]}
    header = json.dumps(
        {
            "__metadata__": {"config": json.dumps(config)},
            "weight": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
    ).encode()
    blob = blobs / "safe-hash"
    blob.write_bytes(struct.pack("<Q", len(header)) + header)
    try:
        (snapshot / "denoiser.safetensors").symlink_to(Path("../../blobs/safe-hash"))
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows does not permit symlinks for this test")
        raise

    overlay = checkpoint.materialize_checkpoint_config(
        snapshot,
        CHECKPOINT_CONFIG,
        tmp_path / "overlays",
        pinned_cache=True,
    )

    assert json.loads((overlay / "config.json").read_text()) == config
    assert (overlay / "denoiser.safetensors").resolve() == blob.resolve()
