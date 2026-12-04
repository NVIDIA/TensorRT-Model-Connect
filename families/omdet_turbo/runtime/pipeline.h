/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/omdet_turbo/runtime/image_preprocess.h"
#include "families/omdet_turbo/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::omdet_turbo {

struct RuntimeConfig {
    PreprocessConfig preprocess;
    std::int32_t vocab_size{49408};
    std::int32_t max_text_len{77};
    std::int32_t text_hidden_size{512};
    std::int32_t class_embed_dim{512};
    std::int32_t num_queries{900};
    std::int32_t max_classes{256};
    std::int32_t max_text_batch{64};
    float score_threshold{0.3F};
    float nms_threshold{0.5F};
};

class OmDetTurboPipeline final : public internal::IModel, public internal::IImageTextToBoxes {
  public:
    OmDetTurboPipeline(std::unique_ptr<ITrtModule> text_encoder,
                       std::unique_ptr<ITrtModule> detector,
                       std::unique_ptr<ClipBpeTokenizer> tokenizer, RuntimeConfig config);

    const char* task() const noexcept override { return internal::IImageTextToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::GroundedBoxesResult run(const internal::ImageTextToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> text_encoder_;
    std::unique_ptr<ITrtModule> detector_;
    std::unique_ptr<ClipBpeTokenizer> tokenizer_;
    RuntimeConfig config_;
};

} // namespace trtmc::omdet_turbo
