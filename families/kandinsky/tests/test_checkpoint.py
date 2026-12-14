# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.kandinsky import checkpoint


@pytest.mark.parametrize("offline", [True, False])
def test_complete_prior_uses_pinned_hub_cache(tmp_path, monkeypatch, offline):
    import huggingface_hub

    download = huggingface_hub.snapshot_download

    def cache_only(*args, **kwargs):
        assert kwargs.get("local_files_only") is True
        return download(*args, **kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cache_only)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", offline)
    cache = tmp_path / "hub"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    local = (
        cache
        / "models--kandinsky-community--kandinsky-2-1-prior"
        / "snapshots"
        / "b726af62d69111bbf62b5d71bb9d90d9867fbce4"
    )
    local.mkdir(parents=True)
    for name in checkpoint.PRIOR_FILES:
        file = local / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    assert checkpoint.resolve_prior() == local


def test_missing_offline_prior_reports_pinned_dependency(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"kandinsky-2-1-prior.*b726af62"):
        checkpoint.resolve_prior()
