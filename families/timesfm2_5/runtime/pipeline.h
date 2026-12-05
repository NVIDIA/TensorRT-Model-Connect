/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::timesfm2_5 {

struct Config {
    std::int32_t context_length{0};
    std::int32_t horizon_length{0};
};

class Pipeline final : public ITimeSeriesForecast {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Config config);
    ForecastResult forecast(const ForecastRequest& request) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    Config config_;
};

} // namespace trtmc::timesfm2_5
