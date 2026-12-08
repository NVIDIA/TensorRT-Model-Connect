/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "prepare.h"
#include "tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>

namespace trtmc::cohere_compass {

struct RuntimeConfig {
    VisionConfig vision;
    int max_tokens, width, head_dim, sliding_window, deepstack, vocab, bos, eos, image_id;
    bool full_attention, sliding_attention;
    float theta;
    std::vector<int> axes;
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<Tokenizer> tokenizer, RuntimeConfig config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::vector<std::vector<float>> encode_image(VisionInput&);
    std::int32_t decode(std::vector<std::int32_t>& ids, const std::vector<Position>& positions,
                        int image_row, const std::vector<std::vector<float>>& features);
    std::unique_ptr<ITrtModule> vision_, decoder_;
    std::unique_ptr<Tokenizer> tokenizer_;
    RuntimeConfig config_;
    std::mutex mutex_;
};

} // namespace trtmc::cohere_compass
