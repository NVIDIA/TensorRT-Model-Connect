# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from families.aura_flow.tests.reference import load_text_encoder


def test_reference_restores_the_checkpoint_shared_embedding(tmp_path):
    import torch
    from safetensors import safe_open
    from transformers import UMT5Config, UMT5EncoderModel

    config = UMT5Config(
        vocab_size=16, d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2,
        tie_word_embeddings=True,
    )
    model = UMT5EncoderModel(config)
    model.save_pretrained(tmp_path)
    with safe_open(tmp_path / "model.safetensors", framework="pt") as weights:
        assert "encoder.embed_tokens.weight" not in weights.keys()
        expected = weights.get_tensor("shared.weight")
    path = tmp_path / "config.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tie_word_embeddings"] = False
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_text_encoder(tmp_path)
    actual = loaded.encoder.embed_tokens.weight
    assert actual is loaded.shared.weight
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
