/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/numeric.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>
namespace trtmc::informer {
class Pipeline final : public internal::IModel,
                       public internal::ISeriesAndCovariatesToPointForecast {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::vector<std::unique_ptr<ITrtModule>>);
    const char* task() const noexcept override {
        return internal::ISeriesAndCovariatesToPointForecast::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::PointForecastResult run(const internal::SeriesAndCovariatesToPointForecastRequest&,
                                      internal::ConfigView) override;

  private:
    std::mutex forecast_mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::vector<std::unique_ptr<ITrtModule>> decoders_;
};
} // namespace trtmc::informer
