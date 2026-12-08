# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.ernie4_5_vl_moe.tests.test_e2e import FAMILY, MANIFESTS, _selected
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
