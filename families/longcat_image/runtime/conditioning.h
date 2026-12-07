/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/longcat_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace trtmc::longcat_image {

constexpr int kInstructionLength = 512;
constexpr int kVocabularySize = 152064;
constexpr int kTextWidth = 3584;

struct Geometry {
    int height;
    int width;
    int vision_height;
    int vision_width;
    int image_tokens() const { return (height / 16) * (width / 16); }
    int vision_tokens() const { return (vision_height / 28) * (vision_width / 28); }
    int text_tokens() const { return vision_tokens() + 2 + kInstructionLength; }
};

struct PromptTemplate {
    std::vector<std::int32_t> prefix;
    std::vector<std::int32_t> suffix;
    int length(const Geometry& geometry) const {
        return static_cast<int>(prefix.size() + suffix.size()) + geometry.text_tokens() - 1;
    }
};

struct PreparedImage {
    std::vector<float> vae_pixels;
    std::vector<float> vision_patches;
};
struct PromptInputs {
    std::vector<std::int32_t> ids;
    std::vector<float> mask;
    std::vector<float> cosine;
    std::vector<float> sine;
};

Geometry checked_geometry(int height, int width);
void validate_vision_dimensions(const Geometry&, int height, int width);
PreparedImage prepare_image(const internal::ImageView& source, const Geometry& geometry);
void validate_instruction(std::string_view prompt);
std::vector<std::int32_t> instruction_ids(const ITokenizer& tokenizer, std::string_view prompt);
PromptInputs prepare_prompt(const ITokenizer& tokenizer, const Geometry&, const PromptTemplate&,
                            std::string_view prompt);

} // namespace trtmc::longcat_image
