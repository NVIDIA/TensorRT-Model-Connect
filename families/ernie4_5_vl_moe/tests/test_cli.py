# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import json

import pytest

from families.ernie4_5_vl_moe.tests.test_e2e import FAMILY, MANIFESTS, _checkpoint, _selected
from tensorrt_model_connect.family_cli import load_family_cli


def test_video_cli_declares_ordered_frame_inputs():
    declaration = load_family_cli("ernie4_5_vl_moe")
    (command,) = declaration["commands"]
    assert command["name"] == "video-to-text"
    assert command["handler"] == "video_to_text"
    assert command["executor"] == "native"
    frame = next(arg for arg in command["arguments"] if arg["name"] == "frames")
    assert frame["flags"] == ["--frame"]
    assert frame["type"] == "path"
    assert frame["action"] == "append" and frame["required"]


@pytest.mark.parametrize("models", [[FAMILY], []])
def test_explicit_unknown_testcase_fails(models):
    options = {"--e2e-model": models, "--e2e-testcase": ["unknown-ernie-case"]}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[]))
    with pytest.raises(pytest.fail.Exception, match="testcase"):
        _selected(request, next(iter(MANIFESTS)))


def test_non_e2e_parameter_cannot_claim_a_testcase():
    config = SimpleNamespace(
        getoption=lambda name, default=None: (
            ["non-e2e-case"] if name == "--e2e-testcase" else default
        )
    )
    unit_test = SimpleNamespace(
        originalname="test_unrelated",
        callspec=SimpleNamespace(params={"case_name": "non-e2e-case"}),
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[unit_test]))
    try:
        with pytest.raises(pytest.fail.Exception, match="not collected"):
            _selected(request, next(iter(MANIFESTS)))
    except pytest.skip.Exception:
        pytest.fail("A unit test parameter hid the unmatched E2E selector")


def test_combined_model_filter_skips_cases_owned_by_another_family():
    options = {"--e2e-model": [FAMILY, "other"], "--e2e-testcase": ["other-case"]}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    other = SimpleNamespace(
        originalname="test_e2e",
        nodeid="families/other/tests/test_e2e.py::test_e2e[other-case]",
        callspec=SimpleNamespace(params={"case_name": "other-case"}),
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[other]))
    with pytest.raises(pytest.skip.Exception, match="Another testcase"):
        _selected(request, next(iter(MANIFESTS)))


def test_partial_snapshot_retries_online(tmp_path, monkeypatch):
    calls = []
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model.safetensors"}})
    )

    def download(*args, **options):
        calls.append(options.get("local_files_only", False))
        if not calls[-1]:
            for filename in (
                "model.safetensors",
                "config.json",
                "tokenizer.model",
                "added_tokens.json",
                "tokenizer_config.json",
                "preprocessor_config.json",
            ):
                (tmp_path / filename).write_text("present")
        return str(tmp_path)

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert _checkpoint(next(iter(MANIFESTS.values()))) == tmp_path
    assert calls == [True, False]
