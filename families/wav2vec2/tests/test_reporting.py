# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.wav2vec2.tests import test_e2e as e2e


def test_missing_audio_retains_selected_recipe(tmp_path, monkeypatch):
    name = "wav2vec2-base-960h"
    _, manifest, case = e2e.CASES[name]
    saved = {}
    monkeypatch.setattr(e2e, "TEST_ROOT", tmp_path)
    monkeypatch.setattr(e2e, "record_evidence", saved.__setitem__)
    with pytest.raises(AssertionError, match="asset does not exist"):
        e2e.test_e2e(tmp_path, name)
    assert saved["inputs"] == {"manifest": manifest, "case": case}


@pytest.mark.parametrize("override", [False, True])
def test_checkpoint_records_the_selected_source(tmp_path, monkeypatch, override):
    from huggingface_hub import constants

    name = "wav2vec2-base-960h"
    _, manifest, case = e2e.CASES[name]
    revision = manifest["hf_revision"]
    cache = tmp_path / "hub"
    snapshot = cache / "models--facebook--wav2vec2-base-960h" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    variable = "TRTMC_WAV2VEC2_MODEL_DIR"
    monkeypatch.delenv(variable, raising=False)
    local = tmp_path / "unverified" / revision
    if override:
        local.mkdir(parents=True)
        monkeypatch.setenv(variable, str(local))
    saved = {}
    monkeypatch.setattr(e2e, "record_evidence", saved.__setitem__)
    monkeypatch.setattr(e2e, "_runtime", lambda: (tmp_path / "trtmc", tmp_path))
    path = local if override else snapshot

    class ReachedBuild(Exception):
        pass

    def capture_build(model_dir, bundle, settings):
        assert model_dir == path
        assert settings is manifest
        raise ReachedBuild

    monkeypatch.setattr(e2e, "_build", capture_build)
    with pytest.raises(ReachedBuild):
        e2e.test_e2e(tmp_path, name)
    assert saved["inputs"]["audio"] == e2e.TEST_ROOT / case["test_input_audio"]
    assert saved["inputs"]["audio"].read_bytes().startswith(b"RIFF")
    assert saved["checkpoint"] == {
        "hf_id": manifest["hf_id"], "requested_revision": revision, "model_dir": str(path.resolve()),
        "source": "local_override" if override else "hf_snapshot", "revision_verified": not override,
        "hf_revision": None if override else revision,
    }
