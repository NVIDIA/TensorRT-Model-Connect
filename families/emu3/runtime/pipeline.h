/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/emu3/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::emu3 {
struct Config {
    int capacity{4480}, vocab_size{184622}, image_token_id{151646}, eos_token_id{151850},
        eol_token_id{151846};
    std::vector<std::int32_t> code_to_token;
};
class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config config_;
};
} // namespace trtmc::emu3
