# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from tools import community_gpu_ci


def test_offline_manifest_selects_its_pinned_checkpoint():
    repository = Path(__file__).resolve().parents[3]

    plan = community_gpu_ci.family_plan(repository, "voice_isolator")

    assert plan.testcases == (
        "voice-isolator-v1-offline-fp16",
        "voice-isolator-v1-offline-fp32",
        "voice-isolator-v1-offline-fp8",
    )
    assert plan.checkpoints == (
        ("inworld/voice-isolator", "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970"),
    )


def test_unverified_model_directory_is_removed_from_checkpoint_environment():
    environment = {
        "HF_HUB_CACHE": "/cache/hub",
        "HF_TOKEN": "staging-token",
        "HUGGING_FACE_HUB_TOKEN": "legacy-staging-token",
        "TRTMC_VOICE_ISOLATOR_MODEL_DIR": "/unverified-local-checkpoint",
    }

    result = community_gpu_ci._checkpoint_environment("voice_isolator", environment, {})

    assert result == {"HF_HUB_CACHE": "/cache/hub"}
    assert environment["TRTMC_VOICE_ISOLATOR_MODEL_DIR"] == "/unverified-local-checkpoint"
    assert environment["HF_TOKEN"] == "staging-token"
    assert environment["HUGGING_FACE_HUB_TOKEN"] == "legacy-staging-token"
