# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.metaclip_2.config import image_normalization, load_json


def test_duplicate_config_keys_are_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"text_config":{"eos_token_id":2,"eos_token_id":3}}')
    with pytest.raises(ValueError, match="duplicate"):
        load_json(path)


@pytest.mark.parametrize("bad_std", [1e-50, 1e50, "0.26", True, float("nan")])
def test_std_must_produce_finite_float32_pixels(bad_std):
    config = {
        "size": {"height": 224, "width": 224},
        "crop_size": {"height": 224, "width": 224},
        "image_processor_type": "CLIPImageProcessor",
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "image_mean": [0.48, 0.46, 0.41],
        "image_std": [0.27, bad_std, 0.28],
    }
    with pytest.raises(ValueError, match="image_std"):
        image_normalization(config, 224)


@pytest.mark.parametrize(
    "bad_pretokenizer", [None, {}, {"type": "Metaspace", "prepend_scheme": "never"}]
)
def test_tokenizer_requires_qualified_metaspace(tmp_path, bad_pretokenizer):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"pre_tokenizer": bad_pretokenizer}))
    with pytest.raises(ValueError, match="Metaspace"):
        tokenizer_data(path, 901629)


def test_tokenizer_rejects_invalid_json_before_build(tmp_path):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text("not JSON")
    with pytest.raises(ValueError, match="Expecting value"):
        tokenizer_data(path, 901629)


def test_layer_norm_epsilon_defaults_only_when_absent():
    from families.metaclip_2.config import tower

    config = {
        "model_type": "metaclip_2_text_model",
        "hidden_act": "gelu",
        "projection_dim": 384,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "num_hidden_layers": 12,
        "intermediate_size": 1536,
    }
    assert tower(config, "text", 384).epsilon == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="layer_norm_eps"):
        tower({**config, "layer_norm_eps": None}, "text", 384)


@pytest.mark.parametrize("setting", ["truncation", "padding"])
def test_tokenizer_rejects_left_padding_and_truncation(tmp_path, setting):
    from families.metaclip_2.config import tokenizer_data

    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({setting: {"direction": "Left"}}))
    with pytest.raises(ValueError, match=f"right-sided tokenizer {setting}"):
        tokenizer_data(path, 901629)


def _unigram_config(charsmap):
    import base64

    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = ("<s>", "<pad>", "</s>", "<unk>", "▁", "x", "<mask>")
    tokenizer = Tokenizer(models.Unigram([(word, 0) for word in words], 3))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    config = json.loads(tokenizer.to_str())
    config["normalizer"] = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Precompiled", "precompiled_charsmap": base64.b64encode(charsmap).decode()},
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
        ],
    }
    return config


def test_tokenizer_rejects_unterminated_precompiled_pool(tmp_path):
    import struct

    from tokenizers import Tokenizer

    from families.metaclip_2.config import tokenizer_data

    charsmap = struct.pack("<II", 1024, 1 << 10) + bytes(1020) + b"\0"
    path = tmp_path / "tokenizer.json"
    valid = json.dumps(_unigram_config(charsmap)).encode()
    path.write_bytes(valid)
    assert tokenizer_data(path, 7) == valid
    malformed = json.dumps(_unigram_config(charsmap + b"x")).encode()
    Tokenizer.from_buffer(malformed)
    path.write_bytes(malformed)
    with pytest.raises(ValueError, match="Precompiled charsmap string pool"):
        tokenizer_data(path, 7)


def test_tokenizer_rejects_added_token_normalized_to_empty(tmp_path):
    import struct

    from tokenizers import Tokenizer

    from families.metaclip_2.config import tokenizer_data

    units = [0] * 256
    units[0] = 1 << 10
    branch = 1 ^ ord("x")
    units[branch] = (1 << 10) | 256 | ord("x")
    units[branch ^ 1] = 0x80000000
    charsmap = struct.pack("<257I", 1024, *units) + b"\0"
    config = _unigram_config(charsmap)
    config["added_tokens"] = [
        {
            "id": 5,
            "content": "x",
            "normalized": True,
            "special": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        }
    ]
    path = tmp_path / "tokenizer.json"
    blob = json.dumps(config).encode()
    assert Tokenizer.from_buffer(blob).normalizer.normalize_str("x") == ""
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="normalizes to an empty string"):
        tokenizer_data(path, 7)


@pytest.mark.parametrize(
    ("index", "unit", "pool", "message"),
    [
        (0, 0, b"\0", "root"),
        (0, (1 << 10) | 256, b"\0", "root"),
        (20, 256 << 10, b"\0", "trie offset"),
        (20, 256, b"\0", "leaf"),
        (20, 0x80000001, b"\0", "replacement offset"),
        (20, 0x80000001, "é\0".encode(), "replacement offset"),
    ],
)
def test_precompiled_charsmap_rejects_invalid_trie_units(index, unit, pool, message):
    import base64
    import struct

    from families.metaclip_2.config import _validate_precompiled_charsmap

    units = [0] * 256
    units[0] = 1 << 10
    units[index] = unit
    charsmap = struct.pack("<257I", 1024, *units) + pool
    with pytest.raises(ValueError, match=f"Precompiled charsmap {message}"):
        _validate_precompiled_charsmap(base64.b64encode(charsmap).decode())


def test_precompiled_charsmap_requires_canonical_base64():
    import base64
    import struct

    from families.metaclip_2.config import _validate_precompiled_charsmap

    charsmap = struct.pack("<II", 1024, 1 << 10) + bytes(1022)
    encoded = base64.b64encode(charsmap).decode()
    malformed = encoded[:-3] + "B=="
    assert base64.b64decode(malformed, validate=True) == charsmap
    with pytest.raises(ValueError, match="Precompiled charsmap header"):
        _validate_precompiled_charsmap(malformed)
    with pytest.raises(ValueError, match="Precompiled charsmap base64"):
        _validate_precompiled_charsmap("!AAA")
