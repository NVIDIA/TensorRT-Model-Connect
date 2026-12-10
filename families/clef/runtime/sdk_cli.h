/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/decision.hpp"
#include "trtmc/task.h"

namespace trtmc::clef {
// read_request() owns decoded RGB values in [0,255]. Convert them to the
// installed SDK's UInt8 pixel format and keep them alive for the call.
class SdkDecisionInput {
  public:
    explicit SdkDecisionInput(const StructuredDecisionRequest& request);
    SdkDecisionInput(const SdkDecisionInput&) = delete;
    SdkDecisionInput& operator=(const SdkDecisionInput&) = delete;
    ScoredAnswersResult run(const Model& model) const;
    const VisualDecisionRecordRequest& visual() const noexcept { return visual_; }
    bool has_media() const noexcept { return !visual_.images.empty() || !visual_.videos.empty(); }

  private:
    std::vector<std::vector<std::uint8_t>> pixels_;
    VisualDecisionRecordRequest visual_;
    std::int32_t state_limit_;
};
} // namespace trtmc::clef
