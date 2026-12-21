# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from families.vits.model import load_weights, tokenizer_vocabulary, validate_config


def test_rejects_mismatched_flow_and_speaker_geometry():
    from transformers import VitsConfig

    config = VitsConfig(flow_size=191).to_dict()
    with pytest.raises(ValueError, match="coupling"):
        validate_config(config)
    config.update(flow_size=192, num_speakers=2)
    with pytest.raises(ValueError, match="speaker"):
        validate_config(config)


def test_rejects_empty_vocoder_residual_blocks():
    from transformers import VitsConfig

    config = VitsConfig().to_dict()
    validate_config(config)
    config.update(resblock_kernel_sizes=[], resblock_dilation_sizes=[])
    with pytest.raises(ValueError, match="at least one vocoder residual block"):
        validate_config(config)


def test_rejects_unavailable_text_normalization(tmp_path):
    config = {
        "language": "eng",
        "is_uroman": False,
        "phonemize": False,
        "add_blank": True,
        "normalize": True,
        "pad_token": "k",
    }
    vocab = {"k": 0, " ": 1, **{f"piece{i}": i for i in range(2, 38)}}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps(config))
    assert tokenizer_vocabulary(tmp_path) == vocab

    path.write_text(json.dumps({**config, "is_uroman": True}))
    with pytest.raises(ValueError, match="character normalization"):
        tokenizer_vocabulary(tmp_path)

    path.write_text(json.dumps(config))
    for missing, replacement in ((" ", "@"), ("piece2", "")):
        invalid = dict(vocab)
        invalid[replacement] = invalid.pop(missing)
        (tmp_path / "vocab.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="invalid English MMS vocabulary"):
            tokenizer_vocabulary(tmp_path)


def test_missing_checkpoint_tensor_cannot_become_initialized_weights(tmp_path):
    from safetensors.torch import load_file, save_file
    from transformers import VitsConfig, VitsModel

    config = VitsConfig(
        hidden_size=8,
        ffn_dim=16,
        flow_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        upsample_initial_channel=16,
        upsample_rates=[2],
        upsample_kernel_sizes=[4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1]],
    )
    VitsModel(config).save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(path)
    del tensors["text_encoder.embed_tokens.weight"]
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing or mismatched"):
        load_weights(tmp_path)
