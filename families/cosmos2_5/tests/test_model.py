# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from tensorrt_model_connect.build import BuildRequest

from families.cosmos2_5 import model


def request_for(root):
    return BuildRequest(
        model_dir=root,
        output_path=root / "test.bundle",
        family="cosmos2_5",
        task="video_text_to_video_edit",
        precision="bf16",
        image_height=256,
        image_width=448,
        video_num_frames=9,
    )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"precision": "fp16"}, "bf16"),
        ({"task": "text_to_video"}, "video_text_to_video_edit"),
        ({"backend": "trt_rtx"}, "trt"),
        ({"context_parallel_size": 2}, "one GPU"),
        ({"video_num_frames": 8}, "video shape"),
    ],
)
def test_build_rejects_incompatible_requests_before_io(tmp_path, overrides, error):
    with pytest.raises(ValueError, match=error):
        model.build(replace(request_for(tmp_path), **overrides), None)


class Writer:
    def __init__(self):
        self.sections = {}
        self.header = None

    def set_header(self, **header):
        self.header = header

    def add_json(self, name, value):
        self.sections[name] = value

    def add_bytes(self, name, value):
        assert name not in self.sections
        self.sections[name] = value


@pytest.mark.parametrize("frames,latent_frames", [(9, 3), (93, 24)])
def test_build_wires_plans_and_vae_statistics(tmp_path, monkeypatch, frames, latent_frames):
    for directory in ("vae", "tokenizer", "transformer", "text_encoder"):
        (tmp_path / directory).mkdir()
    (tmp_path / "tokenizer/tokenizer.json").write_bytes(b"tokenizer")
    (tmp_path / "vae/config.json").write_text(
        json.dumps(
            {
                "_class_name": "AutoencoderKLWan",
                "latents_mean": [0.25] * 16,
                "latents_std": [1.5] * 16,
            }
        )
    )
    safety = tmp_path / "safety"
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "tokenizer.json").write_bytes(b"guard tokenizer")
    monkeypatch.setattr(model, "guardrail_snapshots", lambda: (safety, guard))
    monkeypatch.setattr(model, "guard_configuration", lambda *args: {"prefix": "prefix"})
    monkeypatch.setattr(model, "build_guard_encoder", lambda *args, **kwargs: b"prompt guard")
    monkeypatch.setattr(model, "build_face_detector", lambda *args, **kwargs: b"face guard")
    edge = tmp_path / "edge.safetensors"
    monkeypatch.setattr(model, "resolve_edge_controlnet", lambda: edge)
    monkeypatch.setattr(model, "default_negative_prompt", lambda: "Reference negative conditioning")

    model_grid = (88, 120) if frames == 9 else (32, 56)

    def denoiser(path, controlnet, layout, *, verbose, fp32_compute, quantization):
        assert fp32_compute == (frames == 9)
        assert quantization is None
        del verbose
        assert path == tmp_path / "transformer/diffusion_pytorch_model.safetensors"
        assert controlnet == edge
        assert layout.velocity_shape == (1, 16, latent_frames, *model_grid)
        return b"velocity"

    def prompt(path, *, verbose, fp32_compute):
        assert fp32_compute == (frames == 9)
        del verbose
        assert path == tmp_path / "text_encoder"
        return b"prompt"

    def vae(path, layout, *, encode, verbose, step=None):
        del verbose
        assert path == tmp_path / "vae/diffusion_pytorch_model.safetensors"
        assert layout.velocity_shape == (1, 16, latent_frames, *model_grid)
        role = b"encode" if encode else b"decode"
        if step == "first":
            return role + b" first"
        assert step == ("next" if frames == 93 else None)
        return role

    monkeypatch.setattr(model, "build_denoiser", denoiser)
    monkeypatch.setattr(model, "build_prompt_encoder", prompt)
    monkeypatch.setattr(model, "build_vae", vae)
    writer = Writer()

    model.build(replace(request_for(tmp_path), video_num_frames=frames), writer)

    assert writer.header == {
        "family": "cosmos2_5",
        "task": "video_text_to_video_edit",
        "backend": "trt",
    }
    geometry = {
        "frames": frames,
        "height": 256,
        "width": 448,
        "latents_mean": [0.25] * 16,
        "latents_std": [1.5] * 16,
        "negative_prompt": "Reference negative conditioning",
    }
    if frames == 9:
        geometry.update(model_height=704, model_width=960, fp32_compute=True)
    assert writer.sections["runtime.json"] == geometry
    expected = {
        "tokenizer.json": b"tokenizer",
        "prompt.plan": b"prompt",
        "velocity.plan": b"velocity",
        "vae_encode.plan": b"encode",
        "vae_decode.plan": b"decode",
        "guard_tokenizer.json": b"guard tokenizer",
        "prompt_guard.plan": b"prompt guard",
        "face_guard.plan": b"face guard",
    }
    if frames == 93:
        expected.update(
            {"vae_encode_first.plan": b"encode first", "vae_decode_first.plan": b"decode first"}
        )
    assert {
        section: value
        for section, value in writer.sections.items()
        if section not in {"runtime.json", "guard.json"}
    } == expected


@pytest.mark.parametrize("std", [[0.0] * 16, [True] * 16, [float("nan")] * 16, [1.0] * 15])
def test_vae_statistics_require_positive_finite_scales(tmp_path, std):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {"_class_name": "AutoencoderKLWan", "latents_mean": [0.0] * 16, "latents_std": std}
        )
    )
    with pytest.raises(ValueError, match="latents_std"):
        model.vae_statistics(config)
