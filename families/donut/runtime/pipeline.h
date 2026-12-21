/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::donut {

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::vector<std::string> labels);

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::mutex engine_mutex_;
    std::vector<std::string> labels_;
};

} // namespace trtmc::donut
