# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.squeezebert.support import describe


def test_legacy_checkpoint_resolves_without_architecture_metadata():
    metadata = ModelMetadata(config={"model_type": "squeezebert"}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "squeezebert"
    assert support.default_task == "text_to_token_features"
    assert support.tasks == ("text_to_token_features", "text_to_pooled_features")


def test_different_encoder_is_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "bert"}, model_index={})) is None
