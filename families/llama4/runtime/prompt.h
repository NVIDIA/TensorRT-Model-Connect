/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/llama4/runtime/preprocess.h"
#include "families/llama4/runtime/tokenizer.h"
#include "trtmc/internal/language.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::llama4 {

struct PromptSpecialIds {
    std::int32_t bos{};
    std::int32_t header_start{};
    std::int32_t header_end{};
    std::int32_t eot{};
    std::int32_t boi{};
    std::int32_t eoi{};
    std::int32_t image_placeholder{};
    std::int32_t patch{};
    std::int32_t tile_x_sep{};
    std::int32_t tile_y_sep{};
    std::int32_t tokens_per_tile{};
};

struct EncodedPrompt {
    std::vector<std::int32_t> token_ids;
    std::vector<ProcessedImage> images;
    std::size_t total_tiles{0};
};

EncodedPrompt encode_images_text_prompt(const internal::ImagesTextToTextRequest& request,
                                        const Tokenizer& tokenizer, const PromptSpecialIds& ids,
                                        const PreprocessConfig& preprocess_cfg,
                                        std::size_t max_prompt_tokens);

} // namespace trtmc::llama4
