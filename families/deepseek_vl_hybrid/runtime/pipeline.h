/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/deepseek_vl_hybrid/runtime/image.h"
#include "families/deepseek_vl_hybrid/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::deepseek_vl_hybrid {

inline constexpr std::int32_t kHiddenSize = 4096;
inline constexpr std::int32_t kLayers = 30;
inline constexpr std::int32_t kHeads = 32;
inline constexpr std::int32_t kHeadSize = 128;
inline constexpr std::int32_t kMinimumCapacity = 640;
inline constexpr std::int32_t kMaximumCapacity = 2048;

struct RuntimeConfig {
    std::int32_t max_sequence_length{0};
    std::string prompt_prefix;
    std::string prompt_suffix;
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             std::vector<float> embedding, Tokenizer tokenizer, RuntimeConfig config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::vector<float> prompt(const internal::ImageView&, const std::vector<std::int32_t>&);
    std::vector<float> decode(const std::vector<float>& embedding, std::int32_t& cached);
    std::vector<float> embed(std::int32_t id) const;

    std::mutex run_mutex_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::vector<float> embedding_;
    Tokenizer tokenizer_;
    RuntimeConfig config_;
};

} // namespace trtmc::deepseek_vl_hybrid
