# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next complete-network routing contracts; no checkpoint download."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from families.qwen3_8_flash_next.edge_llm import builder, dispatch


def test_discovery_error_retries_the_unchanged_native_request(tmp_path, monkeypatch, caplog):
    def unavailable():
        raise RuntimeError("optional SDK platform unavailable")

    request = SimpleNamespace(output_path=tmp_path / "model.bundle")
    writer = object()
    calls = []
    monkeypatch.setattr(dispatch, "detect_local_platform", unavailable)
    dispatch.build(request, writer, 255, 256, lambda *args: calls.append(args))
    assert calls == [(request, writer)]
    assert "optional SDK platform unavailable" in caplog.text


def test_edge_publication_error_must_not_retry_native(tmp_path, monkeypatch):
    request = SimpleNamespace(
        output_path=tmp_path / "model.bundle", model_dir=tmp_path, task="text_generation"
    )
    writer = object()
    monkeypatch.setattr(dispatch, "detect_local_platform", lambda: {})
    monkeypatch.setattr(builder, "sdk", lambda *_: builder.Sdk("python", "plugin", "0.12.1", None))
    monkeypatch.setattr(builder, "run_build", lambda *_: None)
    monkeypatch.setattr(builder, "prepare_assets", lambda *_: {})

    def partial_write(received_writer, *_):
        assert received_writer is writer
        raise OSError("partial bundle")

    monkeypatch.setattr(builder, "publish", partial_write)
    with pytest.raises(OSError, match="partial bundle"):
        dispatch.build(request, writer, 255, 256, lambda *_: pytest.fail("retried partial bundle"))


@pytest.mark.parametrize("release", ["0.12.0", "0.12.1"])
@pytest.mark.parametrize("source_install", [False, True])
def test_runner_owns_sdk_even_without_a_packaged_receipt(tmp_path, monkeypatch, release, source_install):
    import tensorrt_model_connect

    module = tmp_path / "active/tensorrt_model_connect"
    spec = tensorrt_model_connect.__spec__
    monkeypatch.setattr(spec, "origin", str(module / "__init__.py"))
    standalone = tmp_path / "standalone"
    target = {"arch": "x86_64", "sm": 80, "cuda_version": "13.3", "tensorrt_version": "11.4.0.106"}

    def install(prefix, version=release):
        receipt = prefix / "share/trtmc/edge-llm.json"
        receipt.parent.mkdir(parents=True)
        (prefix / "plugin.so").touch()
        receipt.write_text(json.dumps({
            "version": version, "schema_version": 2,
            "release_revision": builder.REVISIONS[version] if source_install else None,
            "arch": target["arch"], "architectures": [target["sm"]], "cuda_version": target["cuda_version"],
            "tensorrt_version": target["tensorrt_version"], "plugin": "plugin.so",
        }))

    install(standalone)
    stale = tmp_path / "stale"
    install(stale, "0.12.0")
    malformed = tmp_path / "malformed"
    install(malformed)
    (malformed / "share/trtmc/edge-llm.json").write_text("null")
    monkeypatch.setattr(importlib.import_module("tensorrt_model_connect.build"), "cmake_prefixes",
                        lambda: [malformed, standalone, stale])
    probed = []
    def probe(command, **_):
        prefix = Path(command[-1]).parent
        probed.append(prefix)
        version = json.loads((prefix / "share/trtmc/edge-llm.json").read_text())["version"]
        return SimpleNamespace(stdout=json.dumps([version, target["tensorrt_version"], "5.17.0", True]))
    monkeypatch.setattr(builder.subprocess, "run", probe)
    runner = module / "bin/trtmc"
    runner.parent.mkdir(parents=True)
    runner.touch()
    with pytest.raises(FileNotFoundError, match="SDK receipt"):
        builder.sdk(target, Path(sys.executable))
    install(module)
    packaged_receipt = module / "share/trtmc/edge-llm.json"
    original = packaged_receipt.read_text()
    packaged_receipt.write_text("null")
    with pytest.raises(ValueError, match="SDK receipt"):
        builder.sdk(target, None)
    packaged_receipt.write_text(original)
    packaged = builder.sdk(target, None)
    assert packaged.plugin == module / "plugin.so"
    assert packaged.release == release
    assert packaged.revision == (builder.REVISIONS[release] if source_install else None)
    runner.unlink()
    assert builder.sdk(target, None).plugin == standalone / "plugin.so"
    probed.clear()
    if release == "0.12.1":
        monkeypatch.setattr(importlib.import_module("tensorrt_model_connect.build"), "cmake_prefixes",
                            lambda: [malformed, stale, standalone])
        assert builder.sdk(target, None, speculative=True).plugin == standalone / "plugin.so"
        assert probed == [standalone]
    else:
        with pytest.raises(ValueError, match="matching Edge"):
            builder.sdk(target, None, speculative=True)
        assert not probed
