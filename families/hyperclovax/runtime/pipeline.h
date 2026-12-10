/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/hyperclovax/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::hyperclovax {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t num_layers{0};
    std::int32_t kv_width{0};
    std::int32_t max_sequence_length{0};
    std::int32_t bos_token_id{1};
    std::int32_t eos_token_id{2};
    std::vector<std::int32_t> stop_token_ids;
    bool legacy_primary{false};
};

class Pipeline final : public ITextGeneration,
                       public ITextGenerationDefaults,
                       public internal::IModel,
                       public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    const char* task() const noexcept override {
        return config_.legacy_primary ? ITextGeneration::kTask
                                      : internal::ITextContinuation::kTask.data();
    }
    using ITextGeneration::generate;
    TextResult generate(const std::string& prompt, const TextGenerationConfig&) override;
    std::int32_t default_max_new_tokens() const override;
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;

  private:
    TextResult decode(std::vector<std::int32_t> ids, std::int32_t limit, std::int64_t stop);
    std::mutex execution_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::hyperclovax
