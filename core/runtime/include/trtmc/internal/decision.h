/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"

namespace trtmc::internal {
// The loaded family owns both JSON schemas, question ordering, labels and calibration.
struct DecisionRecordRequest {
    std::string_view document;
};
struct VisualDecisionRecordRequest {
    std::string_view document;
    Span<const ImageView> images;
    Span<const VideoView> videos;
};
class IDecisionRecordToScoredAnswers {
  public:
    using TaskInterface = IDecisionRecordToScoredAnswers;
    static constexpr std::string_view kTask = "decision_record_to_scored_answers";
    virtual ~IDecisionRecordToScoredAnswers() = default;
    virtual StructuredDecisionResult run(const DecisionRecordRequest&, ConfigView) = 0;
};
class IVisualDecisionRecordToScoredAnswers {
  public:
    using TaskInterface = IVisualDecisionRecordToScoredAnswers;
    static constexpr std::string_view kTask = "visual_decision_record_to_scored_answers";
    virtual ~IVisualDecisionRecordToScoredAnswers() = default;
    virtual StructuredDecisionResult run(const VisualDecisionRecordRequest&, ConfigView) = 0;
};
} // namespace trtmc::internal
