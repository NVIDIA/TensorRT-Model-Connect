# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize(
    "geometry", [(23, 320, 320), (24, 520, 320), (88, 704, 1280), (88, 720, 1264)]
)
def test_build_geometry_rejects_uncovered_vae_boundaries(geometry):
    from families.allegro.model import latent_shape

    with pytest.raises(ValueError, match="tile"):
        latent_shape(*geometry)


def test_build_geometry_converts_video_to_checkpoint_latents():
    from families.allegro.model import latent_shape

    assert latent_shape(88, 720, 1280) == (1, 4, 22, 90, 160)
    assert latent_shape(24, 320, 320) == (1, 4, 6, 40, 40)


def test_bf16_shard_loads_without_torch(tmp_path, monkeypatch):
    import json
    import struct
    import sys

    import ml_dtypes

    from families.allegro.checkpoint import SafetensorsDirectory

    header = json.dumps({"weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}})
    (tmp_path / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header.encode() + struct.pack("<HH", 0x3F80, 0xBFC0)
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    directory = SafetensorsDirectory(tmp_path)
    try:
        values = directory["weight"]
        assert values.dtype == ml_dtypes.bfloat16
        assert values.tolist() == [1.0, -1.5]
    finally:
        directory.close()


def test_tokenizer_export_rejects_splitting_special_tokens(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    from families.allegro.tokenizer_asset import tokenizer_json

    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(split_special_tokens=True),
    )
    with pytest.raises(ValueError, match="split_special_tokens"):
        tokenizer_json(tmp_path, 32128)
