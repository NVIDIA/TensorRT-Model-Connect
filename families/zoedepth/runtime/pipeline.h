/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::zoedepth {
class Pipeline final : public IMonocularDepth {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> model);
    MonocularDepthResult estimate_depth(const float*, std::int32_t, std::int32_t) override;

  private:
    std::mutex execution_;
    std::unique_ptr<ITrtModule> model_;
};
} // namespace trtmc::zoedepth
