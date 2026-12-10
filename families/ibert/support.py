# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and Task support for I-BERT."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_TASK = "masked_text_to_token_scores"


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Recognize I-BERT masked-language-model checkpoints (quant_mode=false)."""
    config = metadata.config
    if config.get("model_type") != "ibert":
        return None
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not all(isinstance(item, str) for item in architectures)
        or "IBertForMaskedLM" not in architectures
    ):
        return None
    quant_mode = config.get("quant_mode", False)
    if quant_mode is not False:
        return None
    return FamilySupport(
        tasks=(_TASK,),
        default_task=_TASK,
        default_precision="fp32",
        variants=(Variant("fp32"), Variant("fp16")),
    )
