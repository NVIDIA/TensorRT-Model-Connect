/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/got_ocr2/runtime/image.h"
#include "families/got_ocr2/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::got_ocr2 {

inline constexpr std::int32_t kHiddenSize = 1024;
inline constexpr std::int32_t kVocabularySize = 151860;
inline constexpr std::int32_t kLayers = 24;
inline constexpr std::int32_t kHeads = 16;
inline constexpr std::int32_t kHeadSize = 64;
inline constexpr std::int32_t kImageTokenId = 151859;
inline constexpr std::int32_t kMaximumCapacity = 4096;

struct RuntimeConfig {
    std::int32_t max_sequence_length{0};
    std::int32_t max_new_tokens{0};
    std::vector<std::int32_t> eos_token_ids;
    std::vector<std::int32_t> prompt_prefix_ids;
    std::vector<std::int32_t> prompt_suffix_ids;
    ImageConfig image;

    std::int32_t prompt_length() const {
        return static_cast<std::int32_t>(prompt_prefix_ids.size() + kImageTokens +
                                         prompt_suffix_ids.size());
    }
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             std::vector<float> embedding, Tokenizer tokenizer, RuntimeConfig config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    struct State {
        std::vector<float> key;
        std::vector<float> value;
        std::int32_t length{0};
    };
    std::vector<float> prompt(const internal::ImageView&);
    std::vector<float> decode(const std::vector<float>& embedding, State& state);
    std::vector<float> embed(std::int32_t id) const;
    bool is_eos(std::int32_t id) const;

    std::mutex run_mutex_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::vector<float> embedding_;
    Tokenizer tokenizer_;
    RuntimeConfig config_;
};

} // namespace trtmc::got_ocr2
