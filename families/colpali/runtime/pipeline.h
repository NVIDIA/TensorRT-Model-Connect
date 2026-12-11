/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/colpali/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::colpali {
struct RuntimeConfig {
    std::vector<int32_t> document_ids;
    std::string query_prefix, query_suffix;
    int image_size{}, feature_dim{}, hidden_size{}, image_tokens{}, max_query_length{};
};
std::vector<int32_t> query_tokens(const ITokenizer&, const RuntimeConfig&, std::string_view);
std::vector<float> normalize_image(const internal::ImageView&);
float maxsim(const std::vector<float>& query, const std::vector<float>& document);
class Pipeline final : public internal::IModel, public internal::ITextImageToRelevance {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>,
             RuntimeConfig);
    const char* task() const noexcept override { return "text_image_to_relevance"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::RelevanceResult run(const internal::TextImageToRelevanceRequest&,
                                  internal::ConfigView) override;

  private:
    std::vector<float> embed(std::vector<int32_t>&, std::vector<float>&);
    std::unique_ptr<ITrtModule> vision_, embedding_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::colpali
