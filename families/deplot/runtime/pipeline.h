/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/deplot/runtime/image_preprocess.h"
#include "families/deplot/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <mutex>

namespace trtmc::deplot {

struct Config {
    PreprocessConfig preprocessing;
    std::string fixed_prompt;
    std::int32_t decoder_capacity{0}, num_layers{0}, kv_width{0}, vocab_size{0};
    std::int32_t decoder_start_token_id{0}, eos_token_id{1};
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config);
    const char* task() const noexcept override { return IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
    const std::int32_t default_limit_ = std::min(128, config_.decoder_capacity);
    const internal::ConfigField fields_[10] = {
        {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{default_limit_},
         "Maximum generated tokens; nonpositive selects min(128, decoder capacity)."},
        {"eos_token_id", internal::ConfigKind::I64, std::nullopt,
         "A negative or omitted stop token selects the bundle EOS."},
        {"generation_mode", internal::ConfigKind::String, std::string_view{"auto"},
         "Both auto and raw use the fixed chart prompt."},
        {"top_k", internal::ConfigKind::I64, std::int64_t{1},
         "Greedy generation requires one candidate."},
        {"repetition_penalty", internal::ConfigKind::F64, 1.0,
         "Greedy decoding requires a neutral repetition penalty."},
        {"use_chat_template", internal::ConfigKind::Bool, false,
         "The fixed chart question requires false."},
        {"temperature", internal::ConfigKind::F64, 1.0,
         "Nonnegative temperature. Greedy argmax is deterministic."},
        {"top_p", internal::ConfigKind::F64, 1.0,
         "Probability cutoff in [0,1]. Greedy argmax is deterministic."},
        {"min_p", internal::ConfigKind::F64, 0.0,
         "Probability cutoff in [0,1]. Greedy argmax is deterministic."},
        {"seed", internal::ConfigKind::I64, std::int64_t{-1}, "Greedy decoding does not sample."},
    };
    std::mutex mutex_;
};

} // namespace trtmc::deplot
