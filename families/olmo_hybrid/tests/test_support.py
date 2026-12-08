# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and default task without TensorRT imports."""

from families.olmo_hybrid.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_checkpoint_identity_and_default_task():
    for config in (
        {"model_type": "olmo_hybrid"},
        {"architectures": ["OlmoHybridForCausalLM"]},
    ):
        support = describe(ModelMetadata(config=config, model_index={}))
        assert support is not None
        assert support.tasks == ("text_continuation",)
        assert support.default_task == "text_continuation"
        assert support.default_precision == "bf16"


def test_other_olmo_checkpoints_have_their_own_family():
    config = {"model_type": "olmo3", "architectures": ["Olmo3ForCausalLM"]}
    assert describe(ModelMetadata(config=config, model_index={})) is None
