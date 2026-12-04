/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "image.h"
#include "trtmc/internal/language.h"

#include <cstddef>
#include <string>
#include <vector>

namespace trtmc::qianfan_ocr {

struct PromptImage {
    internal::ImageView image;
    TileGrid grid;
};

struct RenderedPrompt {
    std::string text;
    std::vector<PromptImage> images;
};

RenderedPrompt render_prompt(const internal::ImagesTextToTextRequest& request,
                             const ImageConfig& config, std::size_t context);
void text_rotary(std::size_t start, std::size_t rows, int head_dim, float theta,
                 std::vector<float>& cos, std::vector<float>& sin);
std::int32_t greedy_token(const std::vector<float>& logits, std::size_t tokenizer_size);

} // namespace trtmc::qianfan_ocr
