# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.mpt.support import describe


def test_mpt_causal_checkpoint_has_one_text_continuation_owner():
    metadata = ModelMetadata(
        config={"model_type": "mpt", "architectures": ["MPTForCausalLM"]},
        model_index={},
        files=("config.json", "pytorch_model.bin", "tokenizer.json"),
    )
    family, support = resolve_family(metadata)
    assert family == "mpt"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"


def test_mpt_does_not_claim_another_head():
    metadata = ModelMetadata(
        config={"model_type": "mpt", "architectures": ["MptForSequenceClassification"]},
        model_index={},
    )
    assert describe(metadata) is None
