# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from tensorrt_model_connect.model_support import ModelMetadata

from families.pocket_tts.support import VOICE_FILE, _FLOW, _MIMI, describe


def test_support_requires_mlx_layout_and_conditioning():
    config = {"model_type": "pocket_tts", "flow_lm": deepcopy(_FLOW), "mimi": deepcopy(_MIMI)}
    files = ("model.safetensors", VOICE_FILE)
    info = describe(ModelMetadata(config, {}, files))
    assert info.default_task == "text_to_speech"
    assert info.tasks == ("text_to_speech",)
    assert info.default_precision == "fp32"
    assert describe(ModelMetadata(config, {}, ("model.safetensors",))) is None
    config["mimi"]["channels"] = True
    assert describe(ModelMetadata(config, {}, files)) is None
    assert (
        describe(ModelMetadata({"model_type": "pocket_tts", "hidden_size": 1024}, {}, files))
        is None
    )


def test_selection_scope_rejects_own_mismatch_and_ignores_other_families():
    from types import SimpleNamespace

    from families.pocket_tts.tests.test_e2e import _selected_cases

    def selection(model, testcase):
        values = {
            "--e2e-model": [model],
            "--e2e-testcase": [testcase],
            "--e2e-models-file": None,
        }
        return SimpleNamespace(getoption=values.__getitem__)

    assert _selected_cases(selection("vits", "pocket-tts-en-fp32")) == []
    with pytest.raises(pytest.UsageError, match="No Pocket TTS E2E case"):
        _selected_cases(selection("pocket_tts", "mms-tts-eng-fp32"))


def test_requested_testcase_has_a_collected_e2e(request):
    from families.pocket_tts.tests.test_e2e import _values

    cases = _values(request.config, "--e2e-testcase")
    if (
        cases
        and not request.config.getoption("--e2e-model")
        and not request.config.getoption("--e2e-models-file")
    ):
        collected = set()
        for item in request.session.items:
            if getattr(item, "originalname", "").endswith("_e2e"):
                callspec = getattr(item, "callspec", None)
                if callspec is not None:
                    name = callspec.params.get("case_name")
                    if isinstance(name, str):
                        collected.add(name)
        assert cases <= collected, f"No collected E2E case for {sorted(cases - collected)}"
