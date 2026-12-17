# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.nougat.config import decode_vocabulary


def test_byte_level_vocabulary_follows_ids_and_hides_special_tokens():
    data = {
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"Ġpage": 2, "</s>": 0, "OCR": 1}},
        "added_tokens": [{"id": 0, "content": "</s>", "special": True}],
    }
    assert decode_vocabulary(data, size=3) == (("</s>", "OCR", "Ġpage"), (0,))


@pytest.mark.parametrize("wrong_id", [True, 0, 2, -1])
def test_invalid_vocabulary_ids_fail_before_indexing(wrong_id):
    data = {
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"one": 0, "two": wrong_id}},
        "added_tokens": [],
    }
    with pytest.raises(ValueError, match="vocabulary id"):
        decode_vocabulary(data, size=2)


def test_special_id_must_name_the_same_token():
    data = {
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"one": 0, "two": 1}},
        "added_tokens": [{"id": 0, "content": "two", "special": True}],
    }
    with pytest.raises(ValueError, match="added token"):
        decode_vocabulary(data, size=2)


@pytest.fixture
def model_files(tmp_path, monkeypatch):
    import json

    from families.nougat import config as family_config

    config_json = {
        "model_type": "vision-encoder-decoder",
        "architectures": ["VisionEncoderDecoderModel"],
        "encoder": {
            "model_type": "donut-swin",
            "image_size": [896, 672],
            "depths": [2, 2, 14, 2],
            "embed_dim": 128,
            "hidden_size": 1024,
            "num_channels": 3,
            "num_heads": [4, 8, 16, 32],
            "patch_size": 4,
            "window_size": 7,
        },
        "decoder": {
            "model_type": "mbart",
            "vocab_size": 50_000,
            "d_model": 1024,
            "decoder_layers": 10,
            "decoder_attention_heads": 16,
            "decoder_ffn_dim": 4096,
            "max_position_embeddings": 4096,
            "is_decoder": True,
            "add_cross_attention": True,
            "add_final_layer_norm": True,
            "cross_attention_hidden_size": None,
            "scale_embedding": True,
            "tie_word_embeddings": False,
            "activation_function": "gelu",
            "bos_token_id": 0,
            "pad_token_id": 1,
            "eos_token_id": 2,
        },
    }
    files = {
        "config.json": config_json,
        "generation_config.json": {
            "bos_token_id": 0,
            "pad_token_id": 1,
            "eos_token_id": 2,
            "forced_eos_token_id": 2,
        },
        "preprocessor_config.json": {"image_processor_type": "NougatImageProcessor"},
        "tokenizer_config.json": {
            "tokenizer_class": "NougatTokenizer",
            "clean_up_tokenization_spaces": False,
        },
        "tokenizer.json": {},
    }
    for name, settings in files.items():
        (tmp_path / name).write_text(json.dumps(settings))
    monkeypatch.setattr(
        family_config,
        "decode_vocabulary",
        lambda *_args, **_kwargs: (("<s>", "<pad>", "</s>", "<unk>"), (0, 1, 2, 3)),
    )
    return tmp_path


def test_omitted_options_use_supported_reference_defaults(model_files):
    from families.nougat.config import resolve

    result = resolve(model_files)
    assert result.encoder.eps == 1e-5
    assert result.encoder.sequence_length == 588


@pytest.mark.parametrize(
    ("name", "content", "diagnostic"),
    [
        (
            "preprocessor_config.json",
            '{"image_processor_type":"NougatImageProcessor","do_thumbnail":null}',
            "image processor",
        ),
        ("generation_config.json", '{"bos_token_id":0,"bos_token_id":0}', "duplicate JSON member"),
        (
            "generation_config.json",
            '{"bos_token_id":1,"pad_token_id":1,"eos_token_id":2,"forced_eos_token_id":2}',
            "BOS 0",
        ),
    ],
)
def test_invalid_config_is_rejected(model_files, name, content, diagnostic):
    from families.nougat.config import resolve

    (model_files / name).write_text(content)
    with pytest.raises(ValueError, match=diagnostic):
        resolve(model_files)


def test_missing_generation_config_is_rejected(model_files):
    from families.nougat.config import resolve

    (model_files / "generation_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="generation_config.json"):
        resolve(model_files)


@pytest.mark.parametrize(
    "override",
    [
        '"num_beams":2',
        '"min_length":10',
        '"no_repeat_ngram_size":3',
        '"repetition_penalty":1.2',
        '"bad_words_ids":[[42]]',
    ],
)
def test_greedy_runtime_rejects_unsupported_generation_controls(model_files, override):
    from families.nougat.config import resolve

    generation = model_files / "generation_config.json"
    generation.write_text(generation.read_text().rstrip().removesuffix("}") + "," + override + "}")
    with pytest.raises(ValueError, match="unsupported generation settings"):
        resolve(model_files)
