/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/minimax_m3/runtime/tokenizer.h"
#include "families/minimax_m3/runtime/weights.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_backend.h"

#include <functional>
#include <map>

namespace trtmc::minimax_m3 {
class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(BundleReader reader, IBackend& backend);
    const char* task() const noexcept override { return "text_continuation"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;
    std::vector<float>
    logits(const std::vector<int32_t>& ids,
           const std::function<void(int, const std::vector<float>&)>& observer = {});

  private:
    std::vector<float> step(const std::string&, const std::vector<float>&, const std::string&,
                            int n, int intermediate);
    TextResult generate_ids(std::vector<int32_t>, int count);
    Weights weights_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::map<std::string, std::unique_ptr<ITrtModule>> modules_;
    int capacity_;
    std::vector<int32_t> eos_;
};
} // namespace trtmc::minimax_m3
