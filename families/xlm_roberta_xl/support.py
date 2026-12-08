# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, family_support

_describe = family_support(
    model_types=("xlm-roberta-xl",), tasks=("encoding",),
    default_task="encoding", default_precision="fp32",
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type != "xlm-roberta-xl":
        return None
    return _describe(metadata)
