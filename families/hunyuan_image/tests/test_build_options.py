# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import StringIO

import pytest

from families.hunyuan_image.model import _geometry, _merges, _special_tokens


def test_qwen_merges_keeps_hash_tokens():
    assert _merges(StringIO("#version: 0.2\n# #\n## ##\n")) == [["#", "#"], ["##", "##"]]


@pytest.mark.parametrize("value", [False, True, 0, 64.0])
def test_explicit_noninteger_or_zero_geometry_is_rejected(value):
    with pytest.raises(ValueError):
        _geometry(value, 2048, 1000, 32)


@pytest.mark.parametrize("key", ["00", "+1", " 1", "١", "-1"])
def test_special_token_ids_are_canonical_decimal_strings(key):
    with pytest.raises(ValueError, match="canonical"):
        _special_tokens({"added_tokens_decoder": {key: {"content": "</s>"}}})


def test_cfg_parser_rejects_duplicate_nested_keys(tmp_path):
    from families.hunyuan_image.weights import read_json

    config = tmp_path / "config.json"
    config.write_text('{"nested": {"id": 0, "id": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_json(config)


@pytest.mark.parametrize("count", [1, None])
def test_plan_write_rejects_incomplete_stream_write(count):
    from families.hunyuan_image.weights import write_plan

    class ShortStream:
        def write(self, data):
            assert data == b"plan"
            return count

    with pytest.raises(OSError, match="short"):
        write_plan(ShortStream(), b"plan")


@pytest.mark.parametrize("scale", [True, "0.75", 0, -1, float("inf"), float("nan"), 1e-40, 1e100])
def test_vae_rejects_invalid_scaling_factor(scale):
    from families.hunyuan_image.weights import vae_latent_multiplier

    with pytest.raises(ValueError, match="scaling_factor"):
        vae_latent_multiplier(scale)


def test_vae_accepts_reference_scaling_factor():
    from families.hunyuan_image.weights import vae_latent_multiplier

    assert vae_latent_multiplier(0.75289) == pytest.approx(1 / 0.75289)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vocab_size", 1510.0),
        ("num_layers", True),
        ("relative_attention_num_buckets", 2),
        ("relative_attention_max_distance", 8),
        ("layer_norm_epsilon", float("nan")),
    ],
)
def test_byt5_rejects_invalid_config(field, value):
    from families.hunyuan_image.weights import validate_byt5_config

    config = dict(
        vocab_size=1510,
        num_layers=12,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
        layer_norm_epsilon=1e-6,
        d_model=1472,
        num_heads=6,
        d_kv=64,
        d_ff=3584,
    )
    config[field] = value
    with pytest.raises(ValueError, match=field):
        validate_byt5_config(config)


@pytest.fixture
def vae_config():
    return dict(
        latent_channels=64,
        spatial_compression_ratio=32,
        out_channels=3,
        block_out_channels=[128, 256, 512, 512, 1024, 1024],
        layers_per_block=2,
        upsample_match_channel=True,
        scaling_factor=0.75289,
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"latent_channels": 64.0}, "latent_channels"),
        ({"spatial_compression_ratio": 32.0}, "spatial_compression_ratio"),
        ({"upsample_match_channel": 1}, "upsample_match_channel"),
        ({"block_out_channels": []}, "block_out_channels"),
        ({"block_out_channels": [127, 256, 512, 512, 1024, 1024]}, "block_out_channels"),
        ({"spatial_compression_ratio": 16}, "compression"),
        ({"latent_channels": 96}, "block_out_channels"),
        ({"spatial_compression_ratio": 2, "block_out_channels": [128, 1024]}, "repeat factor"),
    ],
)
def test_vae_rejects_invalid_geometry(vae_config, updates, message):
    from families.hunyuan_image.weights import validate_vae_config

    with pytest.raises(ValueError, match=message):
        validate_vae_config(vae_config | updates)


def test_vae_accepts_reference_geometry(vae_config):
    from families.hunyuan_image.weights import validate_vae_config

    assert validate_vae_config(vae_config) == 1 / 0.75289
