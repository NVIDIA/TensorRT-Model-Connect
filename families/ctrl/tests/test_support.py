# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.ctrl.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_released_ctrl_config_resolves_without_architectures():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "ctrl"},
            model_index={},
            files=("config.json", "pytorch_model.bin", "vocab.json", "merges.txt"),
        )
    )
    assert family == "ctrl"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"


def test_other_ctrl_heads_are_not_claimed():
    for architecture in ("CTRLModel", "CTRLForSequenceClassification"):
        metadata = ModelMetadata(
            config={"model_type": "ctrl", "architectures": [architecture]},
            model_index={},
        )
        assert describe(metadata) is None
