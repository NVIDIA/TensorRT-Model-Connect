/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/owlvit/runtime/image_preprocess_seam.h"
#include "families/owlvit/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace trtmc {

inline constexpr std::size_t kOwlViTMaxPromptBytes = 65536;
inline constexpr std::size_t kOwlViTMaxPhrases = 64;

struct OwlViTRuntimeConfig {
    OwlViTPreprocessConfig preprocess;
    std::int32_t max_text_len{16};
    std::int32_t num_patches{3600};
    std::int32_t grid{60};
    std::int32_t query_dim{512};
    std::int32_t pad_token_id{0};
    float score_threshold{0.1F};
};

// The image tower runs once per request and the text tower once per phrase.
// Everything that depends only on pixels - the boxes and the three per-patch
// class terms - comes out of the image engine, so adding a phrase costs one
// short text pass and a dot product, not another pass over the image.
class OwlViTPipeline final : public internal::IModel, public internal::IImageTextToBoxes {
  public:
    OwlViTPipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   std::shared_ptr<ITokenizer> tokenizer, OwlViTRuntimeConfig config);

    const char* task() const noexcept override { return internal::IImageTextToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::GroundedBoxesResult run(const internal::ImageTextToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::vector<float> embed_query(const std::string& phrase);

    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> text_;
    std::shared_ptr<ITokenizer> tokenizer_;
    OwlViTRuntimeConfig config_;
};

// Split a dotted prompt into phrases, the convention the other family on this
// task already uses. Exposed for the unit test.
std::vector<std::string> split_owlvit_phrases(std::string_view text);

} // namespace trtmc
