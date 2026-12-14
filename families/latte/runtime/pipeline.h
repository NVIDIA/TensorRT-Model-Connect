/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/latte/runtime/scheduler.h"
#include "families/latte/runtime/t5_tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_backend.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::latte {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class LattePipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    LattePipeline(ModuleLoader loader, T5Tokenizer tokenizer);

    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override;

  private:
    ModuleLoader loader_;
    T5Tokenizer tokenizer_;
    DdimScheduler scheduler_;
    std::mutex mutex_;
};

} // namespace trtmc::latte
