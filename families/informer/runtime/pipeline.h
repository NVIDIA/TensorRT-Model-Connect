/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::informer {
class Pipeline final : public IConditionalTimeSeriesForecast {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::vector<std::unique_ptr<ITrtModule>>);
    ForecastResult forecast(const ConditionalForecastRequest&) override;

  private:
    std::mutex forecast_mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::vector<std::unique_ptr<ITrtModule>> decoders_;
};
} // namespace trtmc::informer
