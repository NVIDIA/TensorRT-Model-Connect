/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/pp_doclayout_v2/runtime/postprocess.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>

namespace trtmc::pp_doclayout_v2 {

class Inference {
  public:
    explicit Inference(const FamilyContext& context);

    // Each box uses original-image coordinates. The returned ranks are indexed by detector slot.
    std::pair<std::vector<Candidate>, std::vector<std::size_t>> run(const float* image, int height,
                                                                    int width, bool reading_order);

  private:
    std::unique_ptr<ITrtModule> detector_;
    std::unique_ptr<ITrtModule> order_;
    std::array<float, kClasses> thresholds_{};
    std::array<std::int32_t, kClasses> labels_{};
    std::mutex mutex_;
};

} // namespace trtmc::pp_doclayout_v2
