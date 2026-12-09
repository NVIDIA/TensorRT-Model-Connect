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


@pytest.mark.parametrize(
    ("key", "unsupported"),
    [
        ("hidden_act", "gelu"),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
        ("use_sliding_window", True),
        ("max_window_layers", 27),
        ("layer_types", ["sliding_attention"] * 28),
    ],
)
def test_text_settings_accept_reference_defaults_only(snapshot, key, unsupported):
    from families.ace_step.model import _TEXT_DEFAULTS

    path = snapshot / "text_encoder/config.json"
    baseline = json.loads(path.read_text())
    _validate_snapshot(snapshot)
    path.write_text(json.dumps(dict(baseline, **{key: _TEXT_DEFAULTS[key]})))
    _validate_snapshot(snapshot)
    path.write_text(json.dumps(dict(baseline, **{key: unsupported})))
    with pytest.raises(ValueError, match=key):
        _validate_snapshot(snapshot)


def test_text_settings_reject_scaled_transformers_v5_rope(snapshot):
    path = snapshot / "text_encoder/config.json"
    config = json.loads(path.read_text())
    for rope in (None, {"rope_type": "default", "rope_theta": 1000000}):
        path.write_text(json.dumps(dict(config, rope_parameters=rope)))
        _validate_snapshot(snapshot)
    for rope in (
        {"rope_type": "yarn", "rope_theta": 1000000, "factor": 2.0},
        {"rope_type": "default", "rope_theta": 10000},
    ):
        path.write_text(json.dumps(dict(config, rope_parameters=rope)))
        with pytest.raises(ValueError, match="rope_parameters"):
            _validate_snapshot(snapshot)


def test_tokenizer_helper_uses_native_directory(monkeypatch, tmp_path):
    from families.ace_step.tests.test_e2e import _tokenizer_helper

    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(tmp_path / "build"))
    assert _tokenizer_helper() == tmp_path / "build/test_ace_step_tokenizer"
    monkeypatch.delenv("TRTMC_NATIVE_BUILD_DIR")
    assert _tokenizer_helper() == tmp_path / "runtime/test_ace_step_tokenizer"


def _tokenizer_fixture():
    from families.ace_step.tokenizer_layout import _SPLIT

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
    return layout


def test_tokenizer_rejects_invalid_layout_and_duplicate_records():
    from families.ace_step.tokenizer_layout import validate_layout

    layout = _tokenizer_fixture()
    token = layout["added_tokens"][0]
    validate_layout(layout)
    with pytest.raises(ValueError, match="decoder"):
        validate_layout(dict(layout, decoder=None))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[dict(token, single_word=True)]))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[token, token]))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[dict(token, id=257)]))
    model = layout["model"]
    base_vocab = dict(model["vocab"], **{"<base>": 256})
    with pytest.raises(ValueError, match="added token"):
        validate_layout(
            dict(
                layout,
                model=dict(model, vocab=base_vocab),
                added_tokens=[{"content": "<base>", "id": 257}],
            )
        )
    del base_vocab[next(iter(model["vocab"]))]
    with pytest.raises(ValueError, match="vocabulary IDs"):
        validate_layout(dict(layout, model=dict(model, vocab=base_vocab)))


@pytest.mark.trt
def test_native_tokenizer_validates_added_token_ids(tmp_path):
    import subprocess

    from families.ace_step.tests.test_e2e import _tokenizer_helper

    layout = _tokenizer_fixture()
    vocab = layout["model"]["vocab"]
    vocab["<base>"] = 256
    base = {"content": "<base>", "id": 256}
    added = {"content": "<test>", "id": 257}
    caption = tmp_path / "caption.txt"
    caption.write_text("Jazz with <base> and <test>.")
    path = tmp_path / "tokenizer.json"

    def run(records):
        path.write_text(json.dumps(dict(layout, added_tokens=records)))
        return subprocess.run(
            [_tokenizer_helper(), path, caption], text=True, capture_output=True, timeout=30
        )

    success = run([base, added, {"content": "<|endoftext|>", "id": 258}])
    assert success.returncode == 0, success.stderr
    ids = [int(token) for token in success.stdout.splitlines()]
    assert [token for token in ids if token in (256, 257)] == [256, 257]
    assert ids[-1] == 258
    for records, error in (
        ([base, added, added], "duplicate ACE-Step added token"),
        ([base, dict(added, id=258)], "reference assigns it 257"),
        ([dict(base, id=257)], "reference assigns it 256"),
    ):
        failure = run(records)
        assert failure.returncode != 0
        assert error in failure.stderr
