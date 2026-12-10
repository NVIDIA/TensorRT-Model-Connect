# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.mra.support import TASK, describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_declares_the_masked_lm_task():
    metadata = ModelMetadata(
        config={"model_type": "mra", "architectures": ["MraForMaskedLM"]},
        model_index={},
        files=("config.json", "pytorch_model.bin"),
    )
    support = describe(metadata)
    assert support is not None
    assert support.default_task == TASK
    assert support.tasks == (TASK,)


def test_support_does_not_claim_roberta_tokenizer_source():
    metadata = ModelMetadata(
        config={"model_type": "roberta", "architectures": ["RobertaForMaskedLM"]},
        model_index={},
        files=("config.json", "model.safetensors", "tokenizer.json"),
    )
    assert describe(metadata) is None
