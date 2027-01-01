# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for RoCBert pretraining checkpoints."""

from tensorrt_model_connect.model_support import (
    FamilySupport,
    ModelMetadata,
    Variant,
    family_support,
)

ARCHITECTURE = "RoCBertForPreTraining"
DEFAULT_TASK = "masked_text_to_token_scores"
TASKS = (
    "masked_text_to_token_scores",
    "text_to_pooled_features",
    "text_to_token_features",
)

_ROC_BERT = family_support(
    architectures=(ARCHITECTURE,),
    tasks=TASKS,
    default_task=DEFAULT_TASK,
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def is_roc_bert_config(config: dict[str, object]) -> bool:
    """Return True when config declares a canonical RoCBertForPreTraining checkpoint."""
    if config.get("model_type") != "roc_bert":
        return False
    architectures = config.get("architectures")
    return (
        isinstance(architectures, list)
        and len(architectures) == 1
        and architectures[0] == ARCHITECTURE
    )


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Match only RoCBertForPreTraining checkpoints."""
    if not is_roc_bert_config(metadata.config):
        return None
    return _ROC_BERT(metadata)
