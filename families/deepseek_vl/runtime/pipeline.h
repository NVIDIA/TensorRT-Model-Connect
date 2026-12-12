/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/deepseek_vl/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::deepseek_vl {

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             std::vector<char> embedding, Tokenizer tokenizer, std::int32_t capacity,
             std::int32_t default_output_tokens);

    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    struct State {
        std::vector<float> keys;
        std::vector<float> values;
        std::int32_t length{0};
    };

    void embed(std::int32_t, Span<float>) const;
    std::vector<float> decode(Span<const float> embeddings, State&);

    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::vector<char> embedding_;
    Tokenizer tokenizer_;
    std::int32_t capacity_;
    std::int32_t default_output_tokens_;
    std::mutex mutex_;
};

} // namespace trtmc::deepseek_vl
