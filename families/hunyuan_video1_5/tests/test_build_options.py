# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import StringIO
from types import SimpleNamespace

import pytest

from families.hunyuan_video1_5.model import (
    _geometry,
    _guidance,
    _merges,
    _scheduler,
    _special_tokens,
    build,
)
from families.hunyuan_video1_5.weights import (
    read_json,
    vae_latent_multiplier,
    validate_byt5_config,
    validate_text_encoder_config,
    validate_transformer_config,
    validate_vae_config,
    write_plan,
)


def test_qwen_merges_keeps_hash_tokens():
    assert _merges(StringIO("#version: 0.2\n# #\n## ##\n")) == [["#", "#"], ["##", "##"]]


@pytest.mark.parametrize("value", [False, True, 0, 480.0, 15, 4112])
def test_invalid_spatial_geometry_is_rejected(value):
    with pytest.raises(ValueError):
        _geometry(value, 848, 9, 1000, 16, 4)


@pytest.mark.parametrize("frames", [False, 0, 2, 3, 4, 6, 261, 9.0])
def test_invalid_frame_count_is_rejected(frames):
    with pytest.raises(ValueError):
        _geometry(480, 848, frames, 1000, 16, 4)


def test_geometry_defaults_and_token_limit():
    assert _geometry(None, None, None, None, 16, 4) == (480, 848, 121, 1000)
    assert _geometry(480, 848, 1, 256, 16, 4) == (480, 848, 1, 256)
    with pytest.raises(ValueError, match="4096"):
        _geometry(2048, 2048, 1, 1000, 16, 4)
    with pytest.raises(ValueError, match="65536"):
        _geometry(1024, 1024, 121, 1000, 16, 4)
    with pytest.raises(ValueError, match="max_sequence_length"):
        _geometry(480, 848, 9, 1, 16, 4)
    with pytest.raises(ValueError, match="max_sequence_length"):
        _geometry(480, 848, 9, 1001, 16, 4)


@pytest.mark.parametrize("key", ["00", "+1", " 1", "١", "-1"])
def test_special_token_ids_are_canonical_decimal_strings(key):
    with pytest.raises(ValueError, match="canonical"):
        _special_tokens(
            {"added_tokens_decoder": {key: {"content": "</s>", "lstrip": False, "rstrip": False}}}
        )


def test_json_reader_rejects_duplicate_nested_keys(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"nested": {"id": 0, "id": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_json(config)


@pytest.mark.parametrize("count", [1, None])
def test_plan_write_rejects_incomplete_stream_write(count):
    class ShortStream:
        def write(self, data):
            assert data == b"plan"
            return count

    with pytest.raises(OSError, match="short"):
        write_plan(ShortStream(), b"plan")


@pytest.mark.parametrize(
    "scale", [True, "1.03682", 0, -1, float("inf"), float("nan"), 1e-40, 1e100]
)
def test_vae_rejects_invalid_scaling_factor(scale):
    with pytest.raises(ValueError, match="scaling_factor"):
        vae_latent_multiplier(scale)


def test_vae_accepts_reference_scaling_factor():
    assert vae_latent_multiplier(1.03682) == pytest.approx(1.0 / 1.03682)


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
        _class_name="AutoencoderKLHunyuanVideo15",
        latent_channels=32,
        spatial_compression_ratio=16,
        temporal_compression_ratio=4,
        out_channels=3,
        block_out_channels=[128, 256, 512, 1024, 1024],
        layers_per_block=2,
        upsample_match_channel=True,
        scaling_factor=1.03682,
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"latent_channels": 32.0}, "latent_channels"),
        ({"spatial_compression_ratio": 16.0}, "spatial_compression_ratio"),
        ({"temporal_compression_ratio": 3}, "compression"),
        ({"upsample_match_channel": 1}, "upsample_match_channel"),
        ({"block_out_channels": []}, "block_out_channels"),
        ({"spatial_compression_ratio": 32}, "compression"),
        ({"latent_channels": 48}, "block_out_channels"),
        (
            {
                "spatial_compression_ratio": 2,
                "temporal_compression_ratio": 2,
                "block_out_channels": [64, 1024],
            },
            "repeat factor",
        ),
    ],
)
def test_vae_rejects_invalid_geometry(vae_config, updates, message):
    with pytest.raises(ValueError, match=message):
        validate_vae_config(vae_config | updates)


def test_vae_accepts_reference_geometry(vae_config):
    assert validate_vae_config(vae_config) == pytest.approx(1.0 / 1.03682)


def test_transformer_config_validation():
    valid = {
        "_class_name": "HunyuanVideo15Transformer3DModel",
        "in_channels": 65,
        "out_channels": 32,
        "num_attention_heads": 16,
        "attention_head_dim": 128,
        "num_layers": 54,
        "num_refiner_layers": 2,
        "mlp_ratio": 4.0,
        "patch_size": 1,
        "patch_size_t": 1,
        "qk_norm": "rms_norm",
        "rope_axes_dim": [16, 56, 56],
        "rope_theta": 256.0,
        "task_type": "t2v",
        "text_embed_dim": 3584,
        "text_embed_2_dim": 1472,
        "image_embed_dim": 1152,
        "use_meanflow": False,
    }
    validate_transformer_config(valid)
    for bad in (
        {"task_type": "i2v"},
        {"use_meanflow": True},
        {"in_channels": 64},
        {"rope_axes_dim": [16, 56]},
        {"rope_axes_dim": [16, 56, 54]},
        {"rope_theta": float("inf")},
    ):
        with pytest.raises(ValueError):
            validate_transformer_config(valid | bad)


def test_text_encoder_config_validation():
    valid = {
        "model_type": "qwen2_5_vl_text",
        "hidden_act": "silu",
        "layer_types": ["full_attention"] * 4,
        "rope_scaling": {"rope_type": "default", "mrope_section": [16, 24, 24]},
        "vocab_size": 152064,
        "hidden_size": 3584,
        "num_hidden_layers": 4,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "intermediate_size": 18944,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
    }
    cfg = validate_text_encoder_config(valid)
    assert cfg.head_dim == 128
    for bad in (
        {"model_type": "qwen2_5_vl"},
        {"num_hidden_layers": 2, "layer_types": ["full_attention"] * 2},
        {"layer_types": ["sliding_attention"] * 4},
        {"rms_norm_eps": 0.0},
    ):
        with pytest.raises(ValueError):
            validate_text_encoder_config(valid | bad)


def test_guidance_and_scheduler_validation(tmp_path):
    (tmp_path / "guider").mkdir()
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "guider/guider_config.json").write_text(
        '{"_class_name":"ClassifierFreeGuidance","enabled":true,"guidance_rescale":0.0,'
        '"guidance_scale":6.0,"start":0.0,"stop":1.0,"use_original_formulation":false}',
        encoding="utf-8",
    )
    (tmp_path / "scheduler/scheduler_config.json").write_text(
        '{"_class_name":"FlowMatchEulerDiscreteScheduler","shift":5.0,"num_train_timesteps":1000,'
        '"shift_terminal":null,"invert_sigmas":false,"stochastic_sampling":false,'
        '"use_beta_sigmas":false,"use_dynamic_shifting":false,"use_exponential_sigmas":false,'
        '"use_karras_sigmas":false}',
        encoding="utf-8",
    )
    assert _guidance(tmp_path) == {"scale": 6.0}
    assert _scheduler(tmp_path) == {"shift": 5.0, "train_timesteps": 1000}

    (tmp_path / "guider/guider_config.json").write_text(
        '{"_class_name":"ClassifierFreeGuidance","enabled":true,"guidance_rescale":0.0,'
        '"guidance_scale":-1.0,"start":0.0,"stop":1.0,"use_original_formulation":false}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="guidance_scale"):
        _guidance(tmp_path)

    for bad_shift in (1e-45, 50000.0, 1e12):
        (tmp_path / "scheduler/scheduler_config.json").write_text(
            f'{{"_class_name":"FlowMatchEulerDiscreteScheduler","shift":{bad_shift},'
            '"num_train_timesteps":1000,"shift_terminal":null,"invert_sigmas":false,'
            '"stochastic_sampling":false,"use_beta_sigmas":false,"use_dynamic_shifting":false,'
            '"use_exponential_sigmas":false,"use_karras_sigmas":false}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            _scheduler(tmp_path)


def test_chat_template_and_added_token_flags_are_validated(tmp_path):
    from families.hunyuan_video1_5.model import _validate_chat_template

    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "chat_template.jinja").write_text("custom {{ messages }}", encoding="utf-8")
    with pytest.raises(ValueError, match="chat_template"):
        _validate_chat_template(tmp_path)

    with pytest.raises(ValueError, match="single_word"):
        _special_tokens(
            {
                "added_tokens_decoder": {
                    "1": {"content": "x", "lstrip": False, "rstrip": False, "single_word": True}
                }
            }
        )
    with pytest.raises(ValueError, match="normalized"):
        _special_tokens(
            {
                "added_tokens_decoder": {
                    "1": {"content": "x", "lstrip": False, "rstrip": False, "normalized": True}
                }
            },
            allow_normalized=False,
        )


def test_safetensors_header_validation_rejects_non_float_and_bad_shape(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from families.hunyuan_video1_5.weights import read_safetensors, take

    save_file({"int_weight": np.zeros((2, 2), dtype=np.int32)}, tmp_path / "int.safetensors")
    with pytest.raises(ValueError, match="unsupported dtype"):
        read_safetensors(tmp_path)
    (tmp_path / "int.safetensors").unlink()

    save_file({"w": np.zeros((2, 3), dtype=np.float32)}, tmp_path / "ok.safetensors")
    with pytest.raises(ValueError, match="shape"):
        read_safetensors(tmp_path, expected_shapes={"w": (2, 4)})
    with pytest.raises(ValueError, match="unsupported dtype"):
        take({"i": np.zeros((2,), dtype=np.int32)}, "i", (2,))


def test_e2e_selector_rejects_unknown_and_skips_foreign_without_native_build(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    import sys

    monkeypatch.delenv("TRTMC_NATIVE_BUILD_DIR", raising=False)
    repo_root = Path(__file__).resolve().parents[3]
    e2e = "families/hunyuan_video1_5/tests/test_e2e.py"
    unknown = subprocess.run(
        [sys.executable, "-m", "pytest", e2e, "--e2e-testcase", "does-not-exist", "-q"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert unknown.returncode != 0
    assert "Unmatched --e2e-testcase" in (unknown.stdout + unknown.stderr)

    mixed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            e2e,
            "--e2e-testcase",
            "hunyuan-video1.5-480p-t2v-scene,does-not-exist",
            "-q",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert mixed.returncode != 0
    assert "Unmatched --e2e-testcase" in (mixed.stdout + mixed.stderr)


def test_build_rejects_unsupported_request_options(tmp_path):
    base = dict(
        model_dir=tmp_path,
        task="text_to_video",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        mtp_seq_len=None,
        graph_transform=None,
        fp32_layers=(),
        quantization=None,
        dynamic_kv_cache=False,
    )
    with pytest.raises(NotImplementedError):
        build(SimpleNamespace(**(base | {"dynamic_kv_cache": True})), None)
    for bad in (
        {"precision": "fp16"},
        {"tensor_parallel_size": 2},
        {"quantization": "nvfp4"},
        {"fp32_layers": (0,)},
    ):
        with pytest.raises(ValueError):
            build(SimpleNamespace(**(base | bad)), None)
