# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_luke_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "luke"}, {}))
    assert family == "luke"
    assert support.tasks == ("text_entity_pair_to_relation_scores",)
    assert support.default_task == "text_entity_pair_to_relation_scores"


def test_builder_rejects_word_profile_above_runtime_limit(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.luke.model import build

    config = {
        "architectures": ["LukeForEntityPairClassification"],
        "model_type": "luke",
        "hidden_act": "gelu",
        "use_entity_aware_attention": True,
        "max_position_embeddings": 1024,
        "pad_token_id": 1,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "luke.bundle",
        family="luke",
        precision="fp32",
        task="text_entity_pair_to_relation_scores",
        max_sequence_length=513,
    )
    with pytest.raises(ValueError, match="between 8 and 512 tokens"):
        build(request, None)
