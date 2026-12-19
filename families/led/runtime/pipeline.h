/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/led/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <vector>

namespace trtmc::led {

struct Config {
    std::int32_t hidden_size{0};
    std::int32_t vocab_size{0};
    std::int32_t decoder_layers{0};
    std::int32_t max_source_length{0};
    std::int32_t max_decode_length{0};
    std::int32_t decoder_start_token_id{0};
    std::int32_t eos_token_id{1};
    std::int32_t pad_token_id{0};
};

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config);
    const char* task() const noexcept override {
        return internal::IConditionalTextGeneration::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ConditionalTextGenerationRequest&,
                   internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
    const std::vector<internal::ConfigField> fields_;
};

} // namespace trtmc::led
