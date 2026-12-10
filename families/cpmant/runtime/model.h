/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/cpmant/runtime/kv_cache.h"
#include "families/cpmant/runtime/runtime_config.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>
#include <string>
#include <vector>

namespace trtmc::cpmant {

class CpmAntModel final : public internal::IModel, public internal::ITextContinuation {
  public:
    CpmAntModel(std::unique_ptr<ITrtModule> prefill, std::unique_ptr<ITrtModule> decode,
                std::unique_ptr<KvCache> cache, RuntimeConfig config,
                std::vector<std::string> vocab);

    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override;

  private:
    std::int32_t step(ITrtModule& module, Span<const std::int32_t> tokens);

    std::unique_ptr<ITrtModule> prefill_;
    std::unique_ptr<ITrtModule> decode_;
    std::unique_ptr<KvCache> cache_;
    RuntimeConfig config_;
    std::vector<std::string> vocab_;
    std::mutex generation_;
};

} // namespace trtmc::cpmant
