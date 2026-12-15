# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from families.ace_step_1_5.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family

ROOT_CONFIG = {
    "architectures": ["AceStepConditionGenerationModel"],
    "model_type": "acestep",
    "model_version": "turbo",
    "is_turbo": True,
}
FILES = (
    "config.json",
    "Qwen3-Embedding-0.6B/config.json",
    "Qwen3-Embedding-0.6B/model.safetensors",
    "Qwen3-Embedding-0.6B/tokenizer.json",
    "acestep-v15-turbo/config.json",
    "acestep-v15-turbo/model.safetensors",
    "acestep-v15-turbo/silence_latent.pt",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def test_offline_snapshot_resolves_to_ace_step_1_5(tmp_path: Path):
    for name in FILES:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    (tmp_path / "config.json").write_text(json.dumps(ROOT_CONFIG), encoding="utf-8")
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "ace_step_1_5"
    assert support.tasks == ("text_to_audio",)
    assert support.default_task == "text_to_audio"
    assert support.default_precision == "bf16"


def test_diffusers_pipeline_is_not_claimed_by_ace_step_1_5():
    assert describe(ModelMetadata(ROOT_CONFIG, {"_class_name": "AceStepPipeline"}, FILES)) is None


def test_non_turbo_variant_is_rejected():
    assert describe(ModelMetadata(dict(ROOT_CONFIG, is_turbo=False), {}, FILES)) is None
    assert describe(ModelMetadata(dict(ROOT_CONFIG, model_version="base"), {}, FILES)) is None


def test_missing_required_file_is_rejected():
    files = tuple(name for name in FILES if name != "acestep-v15-turbo/silence_latent.pt")
    assert describe(ModelMetadata(ROOT_CONFIG, {}, files)) is None
