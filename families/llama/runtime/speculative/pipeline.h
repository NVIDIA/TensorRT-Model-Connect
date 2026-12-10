/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/llama/runtime/speculative/eagle3.h"
#include "families/llama/runtime/speculative/engine.h"
#include "families/llama/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"

#include <mutex>

namespace trtmc::llama::speculative {

// These controls operate on the public continuation request and the small verified
// token span returned by the device acceptance policy.
inline constexpr int32_t continuation_budget(int32_t requested) {
    return requested > 0 ? requested : 128;
}
void apply_greedy_stops(Acceptance& accepted, const LlamaSamplingParams& sampling);

class Pipeline final : public ITextGeneration,
                       public internal::IModel,
                       public internal::ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context);
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;
    TextResult generate(const std::string& prompt,
                        const TextGenerationConfig& config = {}) override;
    TextResult generate_ids(const std::vector<std::int32_t>& prompt, int count,
                            bool speculative = true, bool ignore_eos = false, int draft_width = 2,
                            const LlamaSamplingParams& sampling = {});
    int32_t default_max_new_tokens() const override { return continuation_budget(0); }
    const std::vector<int>& accepted_lengths() const { return accepted_lengths_; }

  private:
    std::string primary_;
    std::mutex mutex_;
    std::vector<int32_t> encode(const std::string& prompt, const TextGenerationConfig& config);
    nlohmann::json manifest_;
    std::unique_ptr<Engine> target_, draft_;
    std::unique_ptr<Eagle3> eagle3_;
    DeviceTensor prompt_features_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::int32_t bos_{};
    std::vector<std::int32_t> eos_;
    std::vector<int> accepted_lengths_;
    std::string template_format_;
    int depth_{0};
};

} // namespace trtmc::llama::speculative
