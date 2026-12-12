# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from families.voice_isolator.tests.checkpoint import resolve_checkpoint


MANIFEST = {
    "hf_id": "inworld/voice-isolator",
    "hf_revision": "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
}


def test_local_checkpoint_override_is_not_reported_as_pinned():
    root, revision = resolve_checkpoint(MANIFEST, Path("custom-checkpoint"), None)

    assert root == Path("custom-checkpoint")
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
