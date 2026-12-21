/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/neomme/runtime/image_preprocess.h"
#include "families/neomme/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::neomme {

struct RuntimeConfig {
    std::string precision{"bf16"};
    bool has_mlm_head{true};
    std::int32_t vocab_size{131072};
    std::int32_t vocab_entries{131072};
    std::string vocabulary_id;
    std::int32_t hidden_size{1024};
    std::int32_t num_attention_heads{16};
    std::int32_t patch_size{32};
    std::int32_t patch_dim{3072};
    std::int32_t max_position_embeddings{16384};
    std::int32_t max_sequence_length{2048};
    std::int32_t max_patches{2045};
    std::string pad_token{"<pad>"};
    std::string document_token{"<doc>"};
    std::string image_token{"<img>"};
    std::string mask_token{"<mask>"};
    std::string row_token{"<row>"};
    std::int32_t pad_token_id{0};
    std::int32_t document_token_id{5};
    std::int32_t image_token_id{6};
    std::int32_t mask_token_id{4};
    std::int32_t row_token_id{8};
    PreprocessConfig preprocess;
};

RuntimeConfig parse_runtime_config(const char* data, std::size_t size);

class NeoMMEPipeline final : public internal::IModel,
                             public internal::IImageToTokenFeatures,
                             public internal::ITextToTokenFeatures,
                             public internal::IMaskedTextToTokenScores {
  public:
    NeoMMEPipeline(std::unique_ptr<ITrtModule> engine, std::shared_ptr<NeoMMETokenizer> tokenizer,
                   RuntimeConfig config, std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override;
    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override;
    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView config) override;

  private:
    struct PreparedText {
        std::vector<std::int32_t> ids;
        std::vector<internal::FeatureToken> metadata;
    };

    PreparedText prepare_text(const internal::TextSource& source,
                              internal::ConfigView config) const;
    TensorMap run_forward_unlocked(const std::vector<std::int32_t>& input_ids,
                                   const std::vector<std::int32_t>& position_ids,
                                   const std::vector<std::int32_t>& is_patch,
                                   const std::vector<std::int32_t>& patch_index,
                                   const float* pixel_values, std::int64_t num_patches,
                                   const std::vector<std::int32_t>& selected_positions);

    std::unique_ptr<ITrtModule> engine_;
    std::shared_ptr<NeoMMETokenizer> tokenizer_;
    RuntimeConfig config_;
    std::string primary_task_;
    std::vector<float> dummy_patch_;
    std::mutex mutex_;
};

} // namespace trtmc::neomme
