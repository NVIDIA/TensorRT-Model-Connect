# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.speech_to_text.config import checkpoint_config, positions, required_weights


@pytest.fixture
def config():
    return {
        "model_type": "speech_to_text",
        "d_model": 256,
        "conv_channels": 1024,
        "conv_kernel_sizes": [5, 5],
        "num_conv_layers": 2,
        "input_feat_per_channel": 80,
        "input_channels": 1,
        "encoder_layers": 12,
        "decoder_layers": 6,
        "encoder_ffn_dim": 2048,
        "decoder_ffn_dim": 2048,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 4,
        "max_source_positions": 6000,
        "max_target_positions": 1024,
        "activation_function": "relu",
        "scale_embedding": True,
        "vocab_size": 10000,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
        "is_encoder_decoder": True,
    }


def test_weight_axes(config):
    shape = required_weights(checkpoint_config(config))
    assert shape["model.encoder.conv.conv_layers.0.weight"] == (1024, 80, 5)
    assert shape["model.encoder.conv.conv_layers.1.weight"] == (512, 512, 5)
    assert shape["model.decoder.layers.5.encoder_attn.out_proj.weight"] == (256, 256)
    assert shape["model.encoder.layers.11.fc1.weight"] == (2048, 256)


@pytest.mark.parametrize(
    ("field", "value"),
    [("d_model", 256.0), ("encoder_attention_heads", 3), ("conv_channels", 63),
     ("conv_kernel_sizes", [4, 5]), ("eos_token_id", 10000), ("pad_token_id", 2),
     ("scale_embedding", 1), ("decoder_layers", 1000000), ("tie_word_embeddings", None)],
)
def test_reject_bad_config(config, field, value):
    config[field] = value
    with pytest.raises(ValueError, match=field):
        checkpoint_config(config)


def test_sinusoidal_row_and_padding():
    table = positions(4, 8, 1)
    assert table.shape == (6, 8)
    np.testing.assert_array_equal(table[1], 0.0)
    np.testing.assert_allclose(table[2, :4], np.sin(2 * np.exp(
        -np.log(10000) * np.arange(4) / 3)), atol=2e-7)
    np.testing.assert_allclose(table[2, 4:], np.cos(2 * np.exp(
        -np.log(10000) * np.arange(4) / 3)), atol=2e-7)


def test_omitted_model_geometry_defaults(config):
    actual = checkpoint_config({"model_type": "speech_to_text"})
    assert all(actual[key] == value for key, value in config.items())
    assert actual["tie_word_embeddings"] is True


def test_omitted_preprocessor_options_default(tmp_path):
    from families.speech_to_text.model import _preprocessor

    path = tmp_path / "preprocessor_config.json"
    path.write_text("{}", encoding="utf-8")
    _preprocessor(tmp_path)
    path.write_text('{"normalize_vars": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="normalize_vars"):
        _preprocessor(tmp_path)


def test_omitted_tokenizer_options_default(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from families.speech_to_text.model import _token_pieces

    class Processor:
        def __init__(self, *, model_file):
            assert model_file.endswith("/sentencepiece.bpe.model")

    monkeypatch.setitem(sys.modules, "sentencepiece", SimpleNamespace(SentencePieceProcessor=Processor))
    path = tmp_path / "tokenizer_config.json"
    path.write_text("{}", encoding="utf-8")
    (tmp_path / "vocab.json").write_text('{"<s>":0,"<pad>":1,"</s>":2,"<unk>":3}', encoding="utf-8")
    assert _token_pieces(tmp_path, 4) == ["<s>", "<pad>", "</s>", "<unk>"]
    path.write_text('{"do_upper_case": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="do_upper_case"):
        _token_pieces(tmp_path, 4)

    path.write_text('{"clean_up_tokenization_spaces": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="clean_up_tokenization_spaces"):
        _token_pieces(tmp_path, 4)
    path.write_text('{"clean_up_tokenization_spaces": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="clean_up_tokenization_spaces"):
        _token_pieces(tmp_path, 4)


def test_late_position_uses_fp32_frequency_arithmetic():
    # Transformers 5.2.0 Speech2TextSinusoidalPositionalEmbedding at row 1025.
    columns = [2, 7, 12, 14, 17, 130, 135, 142]
    expected = [
        0.62808287, 0.93201274, 0.88573450, 0.59577298,
        -0.28299770, 0.77814645, 0.36242551, 0.80315286,
    ]
    actual = positions(1025, 256, 1)[1025, columns]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)


def test_generation_requires_explicit_beam_policy(tmp_path):
    import json

    from families.speech_to_text.model import _generation

    config = {
        "bos_token_id": 0, "pad_token_id": 1, "eos_token_id": 2, "decoder_start_token_id": 2,
        "num_beams": 5, "early_stopping": True, "max_length": 200,
    }
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert _generation(tmp_path) == config
    for field, value in (
        ("length_penalty", None), ("do_sample", 1), ("use_cache", None), ("num_beams", 5.0),
        ("early_stopping", 1), ("max_length", None), ("forced_eos_token_id", 2),
    ):
        path.write_text(json.dumps({**config, field: value}), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            _generation(tmp_path)
    for field in ("num_beams", "early_stopping", "max_length"):
        path.write_text(json.dumps({key: value for key, value in config.items() if key != field}), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            _generation(tmp_path)


def test_vocab_rejects_embedded_nul(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from families.speech_to_text.model import _token_pieces

    processor = SimpleNamespace(piece_to_id=lambda _: 4, is_control=lambda _: False,
                                is_byte=lambda _: False, decode=lambda pieces: pieces[0])
    monkeypatch.setitem(sys.modules, "sentencepiece",
                        SimpleNamespace(SentencePieceProcessor=lambda **_: processor))
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "hidden\0suffix": 4}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    with pytest.raises(ValueError, match="NUL"):
        _token_pieces(tmp_path, 5)
