# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.arcee.config import read_config
from families.arcee.model import _validate_generation_config
from families.arcee.tests.test_config import raw_config
from families.arcee.tests.test_e2e import _require_selected


def test_generation_config_rejects_logits_processors_and_wrong_ids():
    config = read_config(raw_config(), 512)
    valid = {"eos_token_id": 128003, "use_cache": False, "_from_model_config": True}
    _validate_generation_config(valid, config)
    for override in (
        {"repetition_penalty": 1.01},
        {"min_new_tokens": 3},
        {"stop_strings": ["Paris"]},
        {"eos_token_id": 128003.0},
        {"use_cache": None},
    ):
        with pytest.raises(ValueError):
            _validate_generation_config(valid | override, config)


def test_unmatched_model_filter_fails_before_gpu():
    config = SimpleNamespace(
        getoption=lambda flag: {"--e2e-model": ["not-an-arcee-case"]}.get(flag)
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[]))
    with pytest.raises(pytest.fail.Exception, match="does not match"):
        _require_selected("afm-4.5b", request)


def test_offline_checkpoint_resolves_legacy_hub_cache(tmp_path, monkeypatch):
    from families.arcee.tests.test_e2e import MANIFEST, _checkpoint_directory

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    directory = tmp_path / "models--arcee-ai--AFM-4.5B" / "snapshots" / MANIFEST["hf_revision"]
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    assert _checkpoint_directory() == directory
