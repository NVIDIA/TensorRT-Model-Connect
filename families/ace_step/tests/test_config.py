# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.ace_step.model import (
    _CONDITION_CONFIG,
    _DIT_CONFIG,
    _SCHEDULER_CONFIG,
    _TEXT_CONFIG,
    _VAE_CONFIG,
    _validate_snapshot,
)
from families.ace_step.tests.test_support import FILES, MODEL_INDEX


@pytest.fixture
def snapshot(tmp_path):
    for name in FILES:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.touch()
    for name, config in {
        "model_index.json": MODEL_INDEX,
        "condition_encoder/config.json": _CONDITION_CONFIG,
        "transformer/config.json": _DIT_CONFIG,
        "scheduler/scheduler_config.json": _SCHEDULER_CONFIG,
        "text_encoder/config.json": _TEXT_CONFIG,
        "vae/config.json": _VAE_CONFIG,
    }.items():
        (tmp_path / name).write_text(json.dumps(config), encoding="utf-8")
    _validate_snapshot(tmp_path)
    return tmp_path


@pytest.mark.parametrize("malformed", ['"num_train_timesteps": true', '"num_train_timesteps": 8,'])
def test_scheduler_metadata_rejects_wrong_types_and_duplicates(snapshot, malformed):
    scheduler = snapshot / "scheduler/scheduler_config.json"
    contents = scheduler.read_text(encoding="utf-8")
    if malformed.endswith(","):
        contents = "{" + malformed + contents[1:]
    else:
        contents = contents.replace('"num_train_timesteps": 1', malformed)
    scheduler.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="num_train_timesteps"):
        _validate_snapshot(snapshot)


def test_transformer_load_ignores_backup_shards(tmp_path):
    from families.ace_step.support import transformer_shards

    transformer = tmp_path / "transformer"
    transformer.mkdir()
    first = transformer / "diffusion_pytorch_model-00001-of-00002.safetensors"
    second = transformer / "diffusion_pytorch_model-00002-of-00002.safetensors"
    for file in (
        first,
        second,
        transformer / "diffusion_pytorch_model-backup-of-00002.safetensors",
    ):
        file.touch()
    assert transformer_shards(tmp_path) == (first, second)


@pytest.mark.parametrize("value", [None, {"rope_type": "linear", "factor": 2.0}])
def test_text_settings_reject_missing_or_alternate_rope(snapshot, value):
    path = snapshot / "text_encoder/config.json"
    config = json.loads(path.read_text())
    if value is None:
        del config["rope_scaling"]
    else:
        config["rope_scaling"] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rope_scaling"):
        _validate_snapshot(snapshot)


def test_tokenizer_helper_uses_native_directory(monkeypatch, tmp_path):
    from families.ace_step.tests.test_e2e import _tokenizer_helper

    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(tmp_path / "build"))
    assert _tokenizer_helper() == tmp_path / "build/test_ace_step_tokenizer"
    monkeypatch.delenv("TRTMC_NATIVE_BUILD_DIR")
    assert _tokenizer_helper() == tmp_path / "runtime/test_ace_step_tokenizer"


def test_tokenizer_rejects_invalid_layout_and_duplicate_records():
    from families.ace_step.tokenizer_layout import _SPLIT, validate_layout

    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    symbols = sorted(
        {chr(value) for value in visible} | {chr(256 + i) for i in range(256 - len(visible))}
    )
    token = {"content": "<test>", "id": 256}
    layout = {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": _SPLIT}, "behavior": "Isolated"},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel"},
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    ],
                    "special_tokens": {"<|endoftext|>": {"ids": [151643]}},
                },
            ],
        },
        "model": {
            "type": "BPE",
            "vocab": {symbol: i for i, symbol in enumerate(symbols)},
            "merges": [],
        },
        "added_tokens": [token],
    }
    validate_layout(layout)
    with pytest.raises(ValueError, match="decoder"):
        validate_layout(dict(layout, decoder=None))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[dict(token, single_word=True)]))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[token, token]))
