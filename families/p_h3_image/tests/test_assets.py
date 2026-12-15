# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess

import pytest

from families.p_h3_image.assets import (
    _QWEN_SPLIT,
    encode_runtime_metadata,
    load_tokenizer,
    validate_vae_statistics,
)


@pytest.fixture
def tokenizer_path(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps({
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": _QWEN_SPLIT},
                     "behavior": "Isolated", "invert": False},
                    {"type": "ByteLevel", "use_regex": False, "add_prefix_space": False},
                ],
            },
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "aa": 1}, "merges": [["a", "a"]]},
        }),
        encoding="utf-8",
    )
    return path


def test_accepts_native_tokenizer_layout(tokenizer_path):
    assert load_tokenizer(tokenizer_path, vocab_size=3) == tokenizer_path.read_bytes()


@pytest.mark.parametrize("kind", ["regex", "merge", "added_id", "invert"])
def test_rejects_incompatible_tokenizer(tokenizer_path, kind):
    document = json.loads(tokenizer_path.read_bytes())
    if kind == "regex":
        document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "["
    elif kind == "merge":
        document["model"]["merges"] = [["a", "missing"]]
    elif kind == "added_id":
        document["added_tokens"] = [{"content": "<extra>", "id": 4}]
    else:
        document["pre_tokenizer"]["pretokenizers"][0]["invert"] = 0
    tokenizer_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible tokenizer"):
        load_tokenizer(tokenizer_path, vocab_size=3)


@pytest.mark.parametrize("kind", ["incomplete", "nan", "utf16"])
def test_rejects_malformed_tokenizer_json(tokenizer_path, kind):
    document = tokenizer_path.read_text(encoding="utf-8")
    if kind == "incomplete":
        tokenizer_path.write_bytes(b"{")
    elif kind == "nan":
        tokenizer_path.write_bytes(('{"unknown": NaN, ' + document[1:]).encode())
    else:
        tokenizer_path.write_bytes(document.encode("utf-16"))
    with pytest.raises(ValueError, match="incompatible tokenizer"):
        load_tokenizer(tokenizer_path, vocab_size=3)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("latents_mean", [0.0] * 23),
        ("latents_mean", [1e40] * 24),
        ("latents_mean", ["1"] * 24),
        ("latents_std", [-1.0] * 24),
        ("latents_std", [1e-50] * 24),
    ],
)
def test_rejects_statistics_incompatible_with_the_native_decoder(field, values):
    stats = {"latents_mean": [0.0] * 24, "latents_std": [1.0] * 24}
    validate_vae_statistics(stats)
    with pytest.raises(ValueError, match="P-H3-Image"):
        validate_vae_statistics({**stats, field: values})


def test_runtime_metadata_retains_only_native_fields():
    config = {
        "text_encoder": {"text_config": {
            "hidden_size": 2560, "num_hidden_layers": 36, "vocab_size": 151936,
            "head_dim": 128,
            "rope_parameters": {"rope_theta": 5000000, "unused": 10**400},
        }},
        "text_connector": {"hidden_state_indices": [13, 19, 25, 31, 36], "unused": 10**400},
        "transformer": {"hidden_size": 5376, "time_embed_dim": 2688, "num_layers": 50},
        "vae": {"decoder_num_layers": 36, "latents_mean": [0.0] * 24, "latents_std": [1.0] * 24},
    }
    encoded = encode_runtime_metadata(
        config, height=1024, width=2048, max_prompt_tokens=128, sigmas=[1.0, 0.0]
    )
    assert b"unused" not in encoded
    assert json.loads(encoded)["text"]["rope_parameters"] == {"rope_theta": 5000000}


def test_native_tokenizer_applies_raw_utf8_byte_limit(tokenizer_path):
    if not os.environ.get("TRTMC_NATIVE_BUILD_DIR"):
        pytest.skip("native tokenizer probe requires TRTMC_NATIVE_BUILD_DIR")
    from .test_e2e import _native_test_binary

    probe = _native_test_binary("test_p_h3_image_tokenizer")
    prefix = [str(probe), str(tokenizer_path)]
    accepted = subprocess.run(
        [*prefix, "a" * 8192], check=True, capture_output=True, text=True, timeout=30
    )
    assert json.loads(accepted.stdout) == [1] * 4096
    rejected = subprocess.run(
        [*prefix, "é" * 4097], capture_output=True, text=True, timeout=30
    )
    assert rejected.returncode == 1
    assert "at most 8192 UTF-8 bytes" in rejected.stderr
