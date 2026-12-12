/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/shieldgemma2/runtime/image_preprocess.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::shieldgemma2 {

struct PolicyDescriptor {
    std::string name;
    std::int32_t seq_len{0};
    std::int32_t image_start{0};
    std::int32_t image_count{0};
    std::int32_t embedding_offset{0};
    std::int32_t text_token_count{0};
};

struct RuntimeConfig {
    PreprocessConfig preprocess;
    std::string vocabulary_id;
    std::int32_t hidden_size{0};
    std::int32_t mm_tokens_per_image{0};
    std::int32_t sliding_window{0};
    std::int32_t min_seq_len{0};
    std::int32_t max_seq_len{0};
    std::vector<PolicyDescriptor> policies;
};

struct AttentionMasks {
    std::vector<float> full;
    std::vector<float> sliding;
};

Span<const internal::ConfigField> config_fields() noexcept;

RuntimeConfig parse_runtime_config(const std::vector<char>& bytes);

AttentionMasks build_attention_masks(std::int32_t seq_len, std::int32_t image_start,
                                     std::int32_t image_count, std::int32_t sliding_window);

float stable_yes_probability(float logit_yes, float logit_no);

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             RuntimeConfig config, std::vector<float> policy_embeddings, std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override;

  private:
    std::vector<std::size_t> resolve_policies(internal::ConfigView config) const;
    std::vector<float> assemble_inputs_embeds(const PolicyDescriptor& policy,
                                              const float* image_features) const;

    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    RuntimeConfig config_;
    std::vector<float> policy_embeddings_;
    std::string primary_task_;
};

} // namespace trtmc::shieldgemma2
