/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "image.h"
#include "kv_cache.h"
#include "tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_backend.h"

#include <memory>
#include <mutex>
#include <type_traits>

namespace trtmc::exaone4_5 {

struct RuntimeConfig {
    int capacity;
    int chunk;
    int hidden_size;
    int layers;
    int kv_heads;
    int head_dim;
    int vocab_size;
    std::int32_t eos;
    std::int32_t image_token;
    ImageConfig image;
};

struct StreamDeleter {
    void operator()(cudaStream_t stream) const noexcept { cudaStreamDestroy(stream); }
};

class ExaoneModel final : public internal::IModel, public internal::IImagesTextToText {
  public:
    ExaoneModel(const BundleReader& reader, IBackend& backend);

    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView supplied) override;

  private:
    std::vector<std::uint16_t> encode_image(const internal::ImageView& image, const Grid& grid);
    void embed(std::int32_t token, std::uint16_t* output) const;
    std::int32_t step(std::uint16_t* data, int rows);

    RuntimeConfig config_;
    Tokenizer tokenizer_;
    std::vector<char> embedding_;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDeleter> stream_;
    std::unique_ptr<KvCache> cache_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::mutex mutex_;
};

} // namespace trtmc::exaone4_5
