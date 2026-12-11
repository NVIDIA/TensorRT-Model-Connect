/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/action.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::decision_transformer {
struct RuntimeConfig {
    int32_t context_length{20};
    int32_t state_dim{11};
    int32_t action_dim{3};
    int32_t max_ep_len{1000};
};
class Pipeline final : public internal::IModel, public internal::ITrajectoryToControlPredictions {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "trajectory_to_control_predictions"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TrajectoryControlPredictionsResult
    run(const internal::TrajectoryToControlPredictionsRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};
} // namespace trtmc::decision_transformer
