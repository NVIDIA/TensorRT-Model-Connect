# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Community GPU staging contract for the CLVP auxiliary weights."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import pytest

from families.clvp.assets import TORTOISE_ID, TORTOISE_REVISION, checkpoint_path
from tools import community_gpu_ci


def test_community_staging_supplies_build_and_reference_without_auxiliary_snapshot(
    tmp_path, monkeypatch
):
    constants = pytest.importorskip("huggingface_hub.constants")
    pytest.importorskip("numpy")

    files = ("diffusion_decoder.pth", "rlg_auto.pth", "rlg_diffuser.pth", "vocoder.pth")
    pinned = f"https://huggingface.co/{TORTOISE_ID}/resolve/{TORTOISE_REVISION}/.models/"
    payloads = {pinned + name: name.encode() for name in files}
    requested = []

    class ExternalAssets:
        @contextmanager
        def open(self, request, timeout):
            url = request.full_url
            requested.append(url)
            with BytesIO(payloads[url]) as response:
                response.geturl = lambda: url
                yield response

    monkeypatch.setattr(
        community_gpu_ci.urllib.request, "build_opener", lambda *_: ExternalAssets()
    )
    plan = community_gpu_ci.family_plan(Path(__file__).resolve().parents[3], "clvp")
    assert plan.external_files == tuple((name, pinned + name) for name in files)

    from .test_e2e import _auxiliary_cache

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    empty_cache = tmp_path / "empty-hub"
    empty_cache.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(empty_cache))
    for key, value in community_gpu_ci._stage_external_files(plan, tmp_path / "external").items():
        monkeypatch.setenv(key, value)
    assert requested == list(payloads)

    cache, reference = _auxiliary_cache(tmp_path)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    for name in files:
        assert (
            checkpoint_path(name).read_bytes() == (reference / name).read_bytes() == name.encode()
        )
    assert not list(empty_cache.iterdir())

    (reference / files[0]).unlink()
    with pytest.raises(FileNotFoundError, match=files[0]):
        _auxiliary_cache(tmp_path / "missing")


def test_e2e_checked_subprocess_preserves_stderr(capsys):
    pytest.importorskip("numpy")

    from .test_e2e import _run_checked

    command = [sys.executable, "-c", "import sys; sys.exit('failed child')"]
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _run_checked(command)
    assert failure.value.stderr == "failed child\n"
    assert capsys.readouterr().err == "failed child\n"
