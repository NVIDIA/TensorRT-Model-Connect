/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>

namespace trtmc::kolors {

struct RuntimeConfig {
    std::int32_t hidden_size{0};
    std::int32_t vocab_size{0};
    std::int32_t max_sequence_length{0};
};

class Pipeline final : public internal::IModel, public internal::ITextToTokenFeatures {
  public:
    using ModuleFactory = std::function<std::unique_ptr<ITrtModule>()>;

    Pipeline(ModuleFactory create_engine, RuntimeConfig config);
    const char* task() const noexcept override { return "text_to_token_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override;

  private:
    ModuleFactory create_engine_;
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};

} // namespace trtmc::kolors
