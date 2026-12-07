# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turbo is opt-in and must not alter the original delivery contract."""

import pytest

from families.minimax_h3 import rtx_model as model, staged_build
from families.minimax_h3.runtime_config_schema import normalize_build_options


def test_turbo_build_profile_is_distinct_but_prompt_stays_dynamic():
    original = model._public_dynamic_profile({})
    turbo = model._public_dynamic_profile({"turbo": True})
    assert original.video_rows == 108576
    assert turbo.video_rows == 113796
    assert turbo.audio_rows == 1206
    assert turbo.text_row_profile == original.text_row_profile == (1, 128, 2641)
    assert turbo.sequence_length == 117643
    assert turbo.first_block_cache  # Split-plan ABI, not a runtime cache policy.


def test_author_canvas_and_frames_require_turbo():
    request = {"height": 736, "width": 1280, "num_frames": 362}
    with pytest.raises(ValueError):
        model._default_canvas_size(request)
    with pytest.raises(ValueError):
        model._default_num_frames(request)
    request["turbo"] = True
    assert model._default_canvas_size(request) == (736, 1280)
    assert model._default_num_frames(request) == 362


@pytest.mark.parametrize(
    "conflict",
    [
        {"first_block_cache": True},
        {"first_block_cache_threshold": 0.3},
        {"quantized_transformer": "base.safetensors"},
        {"quantized_text_encoder": "text.safetensors"},
        {"super_resolution": True},
    ],
)
def test_turbo_rejects_silent_mixed_modes(conflict):
    with pytest.raises(ValueError):
        normalize_build_options({"turbo": True, **conflict})


def test_checkpoint_overrides_need_explicit_turbo():
    with pytest.raises(ValueError, match="require turbo=true"):
        normalize_build_options({"turbo_lora": "adapter.safetensors"})
    assert normalize_build_options({"turbo": True, "first_block_cache": False}) == {
        "turbo": True,
        "first_block_cache": False,
    }


def test_runtime_metadata_never_enables_turbo_cache_or_unauthenticated_ref_workflow():
    arguments = dict(
        trt_version="1.6.1",
        trt_abi="1_6",
        audio_vae_config={
            "decoder_rates": [5, 5, 2, 2, 2, 2, 2],
            "sampling_rate": 32000,
            "latents_mean": [0.0] * 32,
            "latents_std": [1.0] * 32,
        },
        components=staged_build._COMPONENTS,
    )
    original = staged_build._runtime_config(**arguments)
    turbo = staged_build._runtime_config(**arguments, turbo_identity={"lora_strength": 1.0})
    standard_turbo = staged_build._runtime_config(
        **arguments, backend="trt", turbo_identity={"lora_strength": 1.0}
    )
    assert standard_turbo["turbo_noise"] == "philox_cuda_bf16_v1"
    assert "turbo_noise" not in original and "turbo_noise" not in turbo
    assert standard_turbo["denoiser_residual_layout"] == "fp32_v1"
    assert "denoiser_residual_layout" not in original and "denoiser_residual_layout" not in turbo
    assert standard_turbo["engine_backend"] == "trt"
    assert standard_turbo["runtime_memory"] == {"mode": "resident"}
    assert turbo["engine_backend"] == "trt_rtx"
    for field in (
        "sampler",
        "scheduler_grid_points",
        "transformer_forwards",
        "guidance_scale",
        "conditioning",
        "public_workflows",
        "text_encoder_sections",
    ):
        assert standard_turbo[field] == turbo[field]
    assert turbo["denoiser_tail_layer_ranges"] == [[1, 26], [26, 50]]
    assert turbo["denoiser_tail_sections"] == ["denoiser_tail_plan", "denoiser_tail_1_plan"]
    assert "denoiser_tail_layout" not in turbo and "denoiser_tail_layout" not in original
    assert "sampler" not in original
    assert original["scheduler_grid_points"] == 50
    assert original["transformer_forwards"] == 49
    assert original["first_block_cache"] is True
    assert original["num_frames_max"] == 345
    assert turbo["sampler"] == "turbo_euler"
    assert turbo["scheduler_grid_points"] == 9
    assert turbo["transformer_forwards"] == turbo["num_inference_steps"] == 8
    assert turbo["first_block_cache"] is False
    assert turbo["public_workflows"] == ["t2va", "fl2va"]
    assert "ref2va_transformer_ref" not in turbo
    assert turbo["num_frames_max"] == 362
    assert turbo["audio_latent_frames_max"] == 603
    assert turbo["text_rows_max"] == original["text_rows_max"] == 2641


@pytest.mark.parametrize(
    "backend,component,start,end",
    [
        *(("trt", f"denoiser_tail_{i}", 1 + 7 * i, 8 + 7 * i) for i in range(7)),
        ("trt_rtx", "denoiser_tail", 1, 26),
        ("trt_rtx", "denoiser_tail_1", 26, 50),
    ],
)
def test_tail_child_builds_only_its_declared_blocks(
    tmp_path, monkeypatch, backend, component, start, end
):
    from families.minimax_h3 import rtx_dit_builder, turbo_checkpoint

    output = tmp_path / "tail.plan"
    monkeypatch.setattr(staged_build.trt_compat, "configure_backend", lambda **_kwargs: None)

    def load(base, lora, keys, *, workflow):
        assert (base, lora) == (tmp_path / "base", tmp_path / "lora")
        assert workflow == "t2va"
        expected = rtx_dit_builder.tail_checkpoint_keys(
            staged_build._selected_profile(True, backend), block_start=start, block_end=end
        )
        assert keys == expected
        return {}

    def build(_weights, profile, *, block_start, block_end, workspace_bytes, weight_streaming, **_):
        assert (block_start, block_end) == (start, end)
        assert workspace_bytes is None and weight_streaming == (backend == "trt_rtx")
        assert profile.online_attention == (backend == "trt")
        output.write_bytes(b"plan")
        return {"bytes": 4}

    monkeypatch.setattr(turbo_checkpoint, "load_selected_turbo_transformer_weights", load)
    monkeypatch.setattr(rtx_dit_builder, "build_dit_tail_engine", build)
    assert (
        staged_build._main(
            [
                "--child",
                "--backend",
                backend,
                "--component",
                component,
                "--model-dir",
                str(tmp_path),
                "--output",
                str(output),
                "--turbo-transformer",
                str(tmp_path / "base"),
                "--turbo-lora",
                str(tmp_path / "lora"),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "backend,component", [("trt", "denoiser_tail"), ("trt_rtx", "denoiser_tail_0")]
)
def test_tail_child_rejects_other_backend_layout(tmp_path, monkeypatch, backend, component):
    monkeypatch.setattr(staged_build.trt_compat, "configure_backend", lambda **_kwargs: None)
    with pytest.raises(ValueError, match="Invalid MiniMax-H3 denoiser tail"):
        staged_build._build_component(
            component,
            tmp_path,
            tmp_path / "unused.plan",
            backend=backend,
            verbose=False,
            turbo_transformer_path=tmp_path / "base",
            turbo_lora_path=tmp_path / "lora",
        )
