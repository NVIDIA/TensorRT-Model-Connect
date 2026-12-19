# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("luke",),
    architectures=("LukeForEntityPairClassification",),
    tasks=("text_entity_pair_to_relation_scores",),
    default_task="text_entity_pair_to_relation_scores",
    default_precision="fp16",
)
