# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_luke_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "luke"}, {}))
    assert family == "luke"
    assert support.tasks == ("text_entity_pair_to_relation_scores",)
    assert support.default_task == "text_entity_pair_to_relation_scores"
