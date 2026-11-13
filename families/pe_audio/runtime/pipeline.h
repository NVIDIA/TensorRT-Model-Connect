/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/task.h"
#include "trtmc/runtime/trt_module.h"
#include <memory>
namespace trtmc::pe_audio {
class Pipeline final : public IAudioFeatureExtractor {
 public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine);
    AudioFeatureResult extract(const AudioFeatureRequest& request) override;
 private:
    std::unique_ptr<ITrtModule> engine_;
};
}
