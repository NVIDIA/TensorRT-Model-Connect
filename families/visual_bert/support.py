# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VisualBERT pretraining family capability declaration."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

TASK = "text_region_features_to_pretraining_scores"
PRECISIONS = ("fp16", "fp32")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type != "visual_bert" or "VisualBertForPreTraining" not in metadata.architectures:
        return None
    return FamilySupport(
        tasks=(TASK,),
        default_task=TASK,
        default_precision="fp16",
        variants=(
            Variant(precision="fp16"),
            Variant(precision="fp32"),
            Variant(precision="fp16", quantization="fp8"),
        ),
    )
