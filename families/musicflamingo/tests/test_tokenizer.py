# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from families.musicflamingo.config import parse_config
from families.musicflamingo.tokenizer import tokenizer_assets

from .test_config import config_json


def test_generation_can_stop_on_a_base_token(tmp_path):
    fixture = Path(__file__).parent / "data/tokenizer-parity.json"
    tokenizer = json.loads(fixture.read_text())["tokenizer"]
    tokenizer["pre_tokenizer"]["pretokenizers"][1]["trim_offsets"] = True
    raw = {**config_json(), "audio_token_id": 279, "audio_bos_token_id": 280, "audio_eos_token_id": 281}
    config = parse_config(raw)
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    generation = tmp_path / "generation_config.json"
    generation.write_text('{"eos_token_id": 0}')
    assert tokenizer_assets(tmp_path, config)[1] == [0]
    generation.write_text('{"eos_token_id": 279}')
    with pytest.raises(ValueError, match="EOS"):
        tokenizer_assets(tmp_path, config)


def test_rejects_null_model_boolean(tmp_path):
    fixture = Path(__file__).parent / "data/tokenizer-parity.json"
    tokenizer = json.loads(fixture.read_text())["tokenizer"]
    tokenizer["pre_tokenizer"]["pretokenizers"][1]["trim_offsets"] = True
    tokenizer["model"]["fuse_unk"] = None
    raw = {**config_json(), "audio_token_id": 279, "audio_bos_token_id": 280, "audio_eos_token_id": 281}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 283}')
    with pytest.raises(ValueError, match="BPE"):
        tokenizer_assets(tmp_path, parse_config(raw))
