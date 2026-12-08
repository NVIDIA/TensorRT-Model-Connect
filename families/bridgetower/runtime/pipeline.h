/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/bridgetower/runtime/image_preprocess.h"
#include "families/bridgetower/runtime/normalize.h"
#include "families/bridgetower/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::bridgetower {

struct RuntimeConfig {
    std::int32_t hidden_size{1024};
    std::int32_t num_cross_layers{6};
    std::int32_t num_image_tokens{442};
    std::int32_t contrastive_hidden_size{512};
    std::int32_t max_sequence_length{512};
    std::int32_t vocab_size{50265};
    std::int32_t pad_token_id{1};
    std::int32_t bos_token_id{0};
    std::int32_t eos_token_id{2};
    bool has_itc_heads{true};
    bool has_itm_head{true};
    PreprocessConfig preprocess;
};

class Pipeline final : public internal::IModel,
                       public internal::IImageTextToEmbedding,
                       public internal::IImageToEmbedding,
                       public internal::ITextToEmbedding,
                       public internal::ITextImageToRelevance {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
             std::unique_ptr<ITrtModule> cross_modal, std::shared_ptr<Tokenizer> tokenizer,
             RuntimeConfig config, std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::SemanticEmbeddingResult run(const internal::ImageTextToEmbeddingRequest& request,
                                          internal::ConfigView config) override;
    internal::SemanticEmbeddingResult run(const internal::ImageToEmbeddingRequest& request,
                                          internal::ConfigView config) override;
    internal::SemanticEmbeddingResult run(const internal::TextToEmbeddingRequest& request,
                                          internal::ConfigView config) override;
    internal::RelevanceResult run(const internal::TextImageToRelevanceRequest& request,
                                  internal::ConfigView config) override;

  private:
    struct VisionOutputs {
        std::vector<float> image_bridge;
        std::vector<float> image_embed_raw;
    };
    struct TextOutputs {
        std::vector<float> text_bridge;
        std::vector<float> text_embed_raw;
        std::vector<std::int32_t> attention_mask;
        std::int32_t seq_len{0};
    };
    struct CrossModalOutputs {
        std::vector<float> cross_embed_raw;
        std::vector<float> itm_logits;
    };

    VisionOutputs run_vision(const internal::ImageView& image);
    TextOutputs run_text(std::string_view text);
    CrossModalOutputs run_cross_modal(const VisionOutputs& vision, const TextOutputs& text);

    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> text_;
    std::unique_ptr<ITrtModule> cross_modal_;
    std::shared_ptr<Tokenizer> tokenizer_;
    RuntimeConfig config_;
    std::string primary_task_;
    std::mutex vision_mutex_;
    std::mutex text_mutex_;
    std::mutex cross_modal_mutex_;
};

} // namespace trtmc::bridgetower
