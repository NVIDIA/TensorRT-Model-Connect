# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import io
import json
import sys
from types import SimpleNamespace

import pytest

from families.nemotron_bolt.edge_llm import dispatch, builder


def _request(path):
    return SimpleNamespace(
        output_path=path / "model.bundle",
        model_dir=path / "target",
        draft=path / "draft",
        task="vision_language_generation",
        precision="bf16",
    )


def test_discovery_failure_retries_original_pair(tmp_path, monkeypatch, caplog):
    request = _request(tmp_path)
    calls = []

    def unavailable():
        raise RuntimeError("unavailable Edge runtime")

    monkeypatch.setattr(dispatch, "detect_local_platform", unavailable)
    writer = object()
    dispatch.build(request, writer, request.draft, 4096, 8192, lambda *args: calls.append(args))
    assert calls == [(request, writer)] and "unavailable Edge runtime" in caplog.text


def test_native_wheel_does_not_use_external_sdk_receipt(tmp_path, monkeypatch):
    import tensorrt_model_connect

    active = tmp_path / "site-packages/tensorrt_model_connect"
    (active / "bin").mkdir(parents=True)
    (active / "bin/trtmc").touch()
    monkeypatch.setattr(tensorrt_model_connect.__spec__, "origin", str(active / "__init__.py"))

    def external_prefix():
        pytest.fail("native wheel looked outside its package")

    monkeypatch.setattr(
        importlib.import_module("tensorrt_model_connect.build"), "cmake_prefixes", external_prefix
    )
    with pytest.raises(FileNotFoundError, match="SDK receipt"):
        builder.sdk({"sm": 120}, None)


def test_malformed_prepared_output_falls_back_but_partial_write_does_not(
    tmp_path, monkeypatch, caplog
):
    request = _request(tmp_path)
    writer = object()
    calls = []
    monkeypatch.setattr(dispatch, "detect_local_platform", lambda: {"sm": 120})
    pkg = builder.Package(tmp_path / "python", tmp_path / "plugin", "0.12.1", None)
    monkeypatch.setattr(builder, "sdk", lambda *_: pkg)
    monkeypatch.setattr(builder, "run_build", lambda *_: None)
    dispatch.build(request, writer, request.draft, 4096, 8192, lambda *args: calls.append(args))
    assert calls == [(request, writer)] and "Falling back" in caplog.text
    monkeypatch.setattr(builder, "prepare_assets", lambda *_: ({}, {}))

    def broken(received_writer, *_):
        assert received_writer is writer
        raise OSError("partial writer")

    monkeypatch.setattr(builder, "publish", broken)
    with pytest.raises(OSError, match="partial writer"):
        dispatch.build(
            request,
            writer,
            request.draft,
            4096,
            8192,
            lambda *_: pytest.fail("partial writer retried"),
        )


@pytest.mark.parametrize("release", sorted(builder.REVISIONS))
@pytest.mark.parametrize("external", [False, True])
def test_sdk_matches_native_release(tmp_path, monkeypatch, release, external):
    import tensorrt_model_connect

    root = tmp_path / "tensorrt_model_connect"
    (root / "bin").mkdir(parents=True)
    (root / "bin/trtmc").touch()
    monkeypatch.setattr(tensorrt_model_connect.__spec__, "origin", str(root / "__init__.py"))
    target = dict(arch="x86_64", sm=120, tensorrt_version="11.4.0.24", cuda_version="13.4")
    revision = None if external else builder.REVISIONS[release]
    receipt = root / "share/trtmc/edge-llm.json"
    receipt.parent.mkdir(parents=True)
    (root / "plugin.so").touch()
    info = dict(
        arch=target["arch"],
        architectures=[120],
        tensorrt_version=target["tensorrt_version"],
        cuda_version="13.4.1",
        version=release,
        schema_version=2,
        release_revision=revision,
        plugin="plugin.so",
    )
    receipt.write_text(json.dumps(info))
    probe = [release, target["tensorrt_version"], "5.17.0", True]
    monkeypatch.setattr(
        builder.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(probe))
    )
    pkg = builder.sdk(target, sys.executable)
    assert (pkg.release, pkg.revision) == (release, revision)
    other = next(version for version in builder.REVISIONS if version != release)
    probe[0] = other
    with pytest.raises(ValueError, match="match the native SDK"):
        builder.sdk(target, sys.executable)
    probe[0] = release
    info["release_revision"] = builder.REVISIONS[other]
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="matching Edge"):
        builder.sdk(target, sys.executable)


@pytest.mark.parametrize(("limit", "visual_tokens"), [(256, "1024"), (4096, "4096")])
def test_visual_build_profiles_the_requested_input(tmp_path, monkeypatch, limit, visual_tokens):
    calls = []
    monkeypatch.setattr(builder.subprocess, "run", lambda command, **_: calls.append(command))
    pkg = builder.Package(tmp_path / "python", tmp_path / "plugin", "0.12.1", None)
    builder.run_build(tmp_path, None, tmp_path, pkg, limit, 8192, True, io.StringIO())
    language, visual = calls
    assert "--max-image-tokens" not in language
    assert visual[visual.index("--max-image-tokens") + 1] == visual_tokens
