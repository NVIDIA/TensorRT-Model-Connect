# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pinned LocateAnything checkpoint exports vocab/merges without tokenizer.json."""

import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("transformers")


def test_vocab_merges_export_preserves_coordinate_and_unicode_token_ids(tmp_path):
    from tokenizers import ByteLevelBPETokenizer, Tokenizer
    from transformers import Qwen2TokenizerFast
    from families.locateanything.model import _native_tokenizer, _tokenizer_runtime_contract
    from families.locateanything.tests.hf_reference import _LocalTokenizer

    markers = ["<ref>", "</ref>", "<box>", "</box>", "<0>", "<20>", "<999>", "<1000>"]
    probes = ["hello", "Locate a single instance that matches the following description: dog.",
              "<ref>dog</ref><box><0><20><999><1000></box>", "找到图片中的狗。"]
    trained = ByteLevelBPETokenizer()
    trained.train_from_iterator(probes, vocab_size=300, special_tokens=markers)
    trained.save_model(str(tmp_path))
    original = Qwen2TokenizerFast(
        vocab_file=str(tmp_path / "vocab.json"), merges_file=str(tmp_path / "merges.txt"),
        additional_special_tokens=markers)
    original.save_pretrained(tmp_path)
    (tmp_path / "tokenizer.json").unlink()

    native = _native_tokenizer(tmp_path)
    restored = Tokenizer.from_str(native.to_str())
    reference = _LocalTokenizer(tmp_path)
    for text in probes:
        assert restored.encode(text, add_special_tokens=False).ids == original.encode(
            text, add_special_tokens=False)
        assert reference.encode(text) == original.encode(text, add_special_tokens=False)
    framing = _tokenizer_runtime_contract(native)
    assert framing == {"tokenizer_add_special_tokens": False,
                       "tokenizer_prefix_ids": [], "tokenizer_suffix_ids": []}


def test_default_image_context_has_room_for_the_tokenizer_frame():
    from types import SimpleNamespace
    from families.locateanything.model import _LocateAnythingModel, _sequence_length

    config = SimpleNamespace(max_position_embeddings=4096, hidden_size=2048, raw={"vision_config": {}})
    vl = _LocateAnythingModel().get_vl_config(config)

    def encode(prompt):
        assert prompt.count("<IMG_CONTEXT>") == 256
        return SimpleNamespace(ids=[1, 2] + [vl["image_token_id"]] * 256 + [3])

    tokenizer = SimpleNamespace(encode=encode)
    limit = config.max_position_embeddings
    assert _sequence_length("images_text_to_text", None, limit, vl, tokenizer) == 384
    assert _sequence_length("images_text_to_text", 512, limit, vl, tokenizer) == 512
    with pytest.raises(ValueError, match="framed image"):
        _sequence_length("images_text_to_text", 256, limit, vl, tokenizer)
    assert _sequence_length("text_continuation", 256, limit, vl, tokenizer) == 256
    assert _sequence_length("vision_language_generation", 256, limit, vl, tokenizer) == 256
