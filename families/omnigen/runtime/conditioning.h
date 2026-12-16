/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/omnigen/runtime/tokenizer.h"

#include <array>

namespace trtmc::omnigen {

constexpr int kTextTokens = 256;
constexpr int kHeadDim = 96;
constexpr float kMasked = -0x1.fep127F;
constexpr std::string_view kImageTag = "<img><|image_1|></img>";

struct Prompt {
    std::vector<std::int32_t> ids;
    int image_start{-1};
};

struct Condition {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> slots;
    std::vector<float> mask;
};

using RopeFactors = std::array<std::array<float, kHeadDim / 2>, 2>;

std::string image_instruction(std::string_view prompt);
Prompt tokenize(const Tokenizer& tokenizer, std::string_view instruction, int image_tokens);
Condition condition(Prompt prompt, int image_tokens);
std::pair<std::vector<float>, std::vector<float>> rotary(int padding, int length, int actual_max,
                                                         const RopeFactors& factors);
std::array<float, 256> time_embedding(float value);

} // namespace trtmc::omnigen
