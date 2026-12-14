/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/git/runtime/image_preprocess.h"
#include "families/git/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>

namespace trtmc::git {

struct Config {
    GitPreprocessConfig preprocess;
    std::int32_t hidden_size{0};
    std::int32_t num_layers{0};
    std::int32_t visual_tokens{0};
    std::int32_t max_sequence_length{0};
    std::int32_t vocab_size{0};
    std::int32_t bos_token_id{101};
    std::int32_t eos_token_id{102};
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> prefill,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> vision_, prefill_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
    const std::int32_t default_limit_ = std::min(17, std::max(1, config_.max_sequence_length)) - 1;
    const internal::ConfigField fields_[10] = {
        {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{default_limit_},
         "Target token limit. Omitted or nonpositive uses min(16, text capacity minus one)."},
        {"eos_token_id", internal::ConfigKind::I64, std::nullopt,
         "Stop token override; omitted or negative uses checkpoint SEP."},
        {"generation_mode", internal::ConfigKind::String, std::string_view{"auto"},
         "Raw greedy captioning accepts auto or raw."},
        {"use_chat_template", internal::ConfigKind::Bool, false,
         "Caption prefixes use no chat template."},
        {"top_k", internal::ConfigKind::I64, std::int64_t{1},
         "Greedy generation requires one candidate."},
        {"repetition_penalty", internal::ConfigKind::F64, 1.0,
         "The checkpoint uses a neutral repetition penalty."},
        {"temperature", internal::ConfigKind::F64, 1.0,
         "Nonnegative temperature; greedy decoding selects argmax."},
        {"top_p", internal::ConfigKind::F64, 1.0,
         "Nucleus cutoff in [0,1]; greedy decoding selects argmax."},
        {"min_p", internal::ConfigKind::F64, 0.0,
         "Probability cutoff in [0,1]; greedy decoding selects argmax."},
        {"seed", internal::ConfigKind::I64, std::int64_t{-1},
         "Signed int32 seed; greedy output is deterministic."},
    };
};

} // namespace trtmc::git
