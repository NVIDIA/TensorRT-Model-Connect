/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
namespace trtmc::bros {
struct Config {
    int capacity{128};
    int hidden{768};
    int vocab{30522};
    int types{2};
    int pad{0};
};
class Pipeline final : public internal::IModel,
                       public internal::IDocumentTokensToTokenAndPooledFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Config config);
    const char* task() const noexcept override {
        return IDocumentTokensToTokenAndPooledFeatures::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IDocumentTokensToTokenAndPooledFeatures>(*this)};
    }
    internal::DocumentTokenAndPooledFeaturesResult
    run(const internal::DocumentTokensToTokenAndPooledFeaturesRequest& request,
        internal::ConfigView config) override;

  private:
    std::mutex execution_;
    // Keep uploads alive until after the engine's stream is torn down.
    std::vector<std::int32_t> ids_, segments_;
    std::vector<float> boxes_, mask_;
    std::unique_ptr<ITrtModule> engine_;
    Config c_;
};
} // namespace trtmc::bros
