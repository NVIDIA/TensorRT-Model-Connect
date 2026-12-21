/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/upernet/runtime/image_preprocess.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <mutex>

namespace trtmc::upernet {

struct Config {
    UpernetPreprocessConfig preprocessing;
    std::int32_t num_classes{0};
};

class Pipeline final : public ISegmentation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> module, Config config);
    SegmentResult segment(const float* pixels, std::int32_t height, std::int32_t width) override;

  private:
    std::mutex segmentation_mutex_;
    std::unique_ptr<ITrtModule> module_;
    Config config_;
};

} // namespace trtmc::upernet
