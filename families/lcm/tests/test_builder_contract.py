# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Component contracts and conditioning math before engine publication."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tensorrt as trt

from families.lcm import config, model, unet_builder


def test_resolver_retains_checkpoint_activation_and_decoder_options(tmp_path):
    components = {
        "unet": {
            "in_channels": 4,
            "block_out_channels": [8, 16, 32, 32],
            "layers_per_block": 1,
            "attention_head_dim": 2,
            "cross_attention_dim": 8,
            "time_cond_proj_dim": 8,
            "freq_shift": 1,
            "flip_sin_to_cos": False,
        },
        "vae": {
            "latent_channels": 4,
            "block_out_channels": [8, 16, 32, 32],
            "layers_per_block": 1,
            "mid_block_add_attention": False,
        },
        "text_encoder": {
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": 8,
            "hidden_act": "gelu",
        },
    }
    (tmp_path / "model_index.json").write_text("{}")
    for name, value in components.items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(value))
    resolved = config.resolve(tmp_path, latent_size=8)
    assert resolved["text_encoder"]["hidden_act"] == "gelu"
    assert resolved["vae"]["mid_block_add_attention"] is False
    assert resolved["unet"]["freq_shift"] == 1
    assert resolved["unet"]["flip_sin_to_cos"] is False

    # Admission must reject topologies and normalization math the plans do not implement.
    for patch, message in [
        ({"unet": {"norm_eps": 0.001}}, "norm_eps"),
        ({"unet": {"in_channels": 8}, "vae": {"latent_channels": 8}}, "four latent"),
        ({"unet": {"cross_attention_dim": 16}}, "CLIP hidden width"),
    ]:
        changed = json.loads(json.dumps(components))
        for component, values in patch.items():
            changed[component].update(values)
        for name, values in changed.items():
            (tmp_path / name / "config.json").write_text(json.dumps(values))
        with pytest.raises(ValueError, match=message):
            config.resolve(tmp_path, latent_size=8)


@pytest.mark.parametrize("shift,flip", [(0, True), (1, False)])
@pytest.mark.parametrize("channels", [8, 33])
def test_timestep_embedding_matches_diffusers(monkeypatch, shift, flip, channels):
    import torch
    from diffusers.models.embeddings import get_timestep_embedding

    def layer(value):
        return SimpleNamespace(get_output=lambda _: value)

    class Network:
        def add_elementwise(self, first, second, operation):
            assert operation == trt.ElementWiseOperation.PROD
            return layer(first * second)

        def add_unary(self, value, operation):
            return layer(np.cos(value) if operation == trt.UnaryOperation.COS else np.sin(value))

    monkeypatch.setattr(
        unet_builder.g, "add_constant", lambda _n, _s, value, dtype: value.astype(dtype)
    )
    monkeypatch.setattr(unet_builder.g, "_retype", lambda _n, value, _dtype: value)
    monkeypatch.setattr(
        unet_builder.g, "concat", lambda _n, values, axis: np.concatenate(values, axis)
    )
    times = np.array([[125]], dtype=np.float32)
    actual = unet_builder._timestep_embedding(
        Network(), times, channels, freq_shift=shift, flip_sin_to_cos=flip
    )
    expected = get_timestep_embedding(
        torch.from_numpy(times[:, 0]), channels, downscale_freq_shift=shift, flip_sin_to_cos=flip
    ).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("alphas,train_steps", [([0.9, 0.0], 2), ([0.9, 0.8, 0.7], 2)])
@pytest.mark.parametrize("guidance_width", [1, 2, 3, 8])
def test_invalid_scheduler_is_rejected_before_compilation(
    monkeypatch, tmp_path, alphas, train_steps, guidance_width
):
    from diffusers import LCMScheduler

    cfg = {
        "text_encoder_2": None,
        "text_encoder": {"hidden_act": "quick_gelu"},
        "unet": {"time_cond_proj_dim": guidance_width},
        "vae": {"block_out_channels": [8, 16, 32, 32]},
    }
    monkeypatch.setattr(model.config_module, "resolve", lambda *_a, **_k: cfg)
    scheduler = SimpleNamespace(
        alphas_cumprod=np.array(alphas),
        config=SimpleNamespace(
            prediction_type="epsilon",
            thresholding=False,
            clip_sample=False,
            num_train_timesteps=train_steps,
            original_inference_steps=2,
            timestep_scaling=10,
        ),
    )
    monkeypatch.setattr(LCMScheduler, "from_pretrained", lambda *_a, **_k: scheduler)
    request = SimpleNamespace(
        task="image_generation",
        backend="trt",
        dynamic_kv_cache=False,
        precision="fp32",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=(),
        max_sequence_length=None,
        video_num_frames=None,
        mtp_seq_len=None,
        image_height=512,
        image_width=512,
        model_dir=tmp_path,
    )
    with pytest.raises(
        ValueError, match="guidance conditioning" if guidance_width < 4 else "scheduler state"
    ):
        model.build(request, None)


@pytest.mark.parametrize("value", [0, -0.18215, float("nan"), float("inf"), 1e40, 1e-60])
def test_invalid_vae_scaling_is_rejected(value):
    with pytest.raises(ValueError, match="scaling factor"):
        config._scaling_factor({"scaling_factor": value})
    assert config._scaling_factor({}) > 0


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_unsupported_precision_is_rejected_before_reading_weights(tmp_path, precision):
    request = SimpleNamespace(
        task="image_generation",
        backend="trt",
        dynamic_kv_cache=False,
        precision=precision,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=(),
        max_sequence_length=None,
        video_num_frames=None,
        mtp_seq_len=None,
        image_height=512,
        image_width=512,
        model_dir=tmp_path,
    )
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        model.build(request, None)
