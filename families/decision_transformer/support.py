# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership of the trajectory-conditioned Decision Transformer architecture."""
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("decision_transformer",),
    architectures=("DecisionTransformerModel",),
    tasks=("trajectory_to_control_predictions",),
    default_task="trajectory_to_control_predictions",
)
