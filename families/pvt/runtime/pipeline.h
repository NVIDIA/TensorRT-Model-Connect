/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/pvt/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>
#include <string>

namespace trtmc::pvt {

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> classifier, PvtPreprocessConfig preprocess,
             std::int32_t classes, std::vector<std::string> labels, std::string vocabulary_id);

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> classifier_;
    PvtPreprocessConfig preprocess_;
    std::int32_t classes_;
    std::vector<std::string> labels_;
    std::string vocabulary_id_;
    std::mutex inference_mutex_;
};

} // namespace trtmc::pvt
