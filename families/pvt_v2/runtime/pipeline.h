/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/pvt_v2/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>

namespace trtmc::pvt_v2 {

inline constexpr std::size_t kClassCount = 1000;
inline constexpr char kVocabularyId[] = "OpenGVLab/pvt_v2_b0";

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> classifier, PvtV2PreprocessConfig preprocess);

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> classifier_;
    PvtV2PreprocessConfig preprocess_;
    std::vector<std::string> labels_;
    std::mutex requests_;
};

} // namespace trtmc::pvt_v2
