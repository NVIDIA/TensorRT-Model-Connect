/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/colqwen2/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::colqwen2 {
struct Config {
    int hidden_size{1536};
    std::string primary_task{"image_to_retrieval_vectors"};
    std::vector<float> mean, standard_deviation;
};
class Pipeline final : public IMultiVectorRetrieval,
                       public internal::IModel,
                       public internal::ITextToTokenFeatures,
                       public internal::IImageToRetrievalVectors {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    const char* task() const noexcept override { return config_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest&,
                                      internal::ConfigView) override;
    internal::FloatMatrix run(const internal::ImageToRetrievalVectorsRequest&,
                              internal::ConfigView) override;
    MultiVectorEmbeddingResult embed_query(const std::string&) override;
    std::pair<std::int32_t, std::int32_t> document_image_shape() const noexcept override {
        return {224, 224};
    }
    MultiVectorEmbeddingResult embed_document(Span<const float>, int, int) override;

  private:
    std::vector<int32_t> query_ids(std::string_view) const;
    MultiVectorEmbeddingResult query_vectors(const std::vector<int32_t>&);
    MultiVectorEmbeddingResult document_vectors(std::vector<float> pixels);
    MultiVectorEmbeddingResult encode(const std::vector<std::int32_t>&, std::vector<float>, bool);
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config config_;
    std::mutex mutex_;
};
} // namespace trtmc::colqwen2
