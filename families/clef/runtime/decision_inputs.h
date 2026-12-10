/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/decision.h"

namespace trtmc::clef {
StructuredDecisionRequest make_visual_record(const internal::VisualDecisionRecordRequest& request,
                                             std::int32_t max_state_tokens);
} // namespace trtmc::clef
