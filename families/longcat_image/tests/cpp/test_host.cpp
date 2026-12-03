/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_image/runtime/conditioning.h"
#include "families/longcat_image/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

using namespace trtmc::longcat_image;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

class TokenizerProbe final : public ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text, std::size_t limit) const override {
        calls.push_back(text);
        budgets.push_back(limit);
        return {42};
    }
    std::string decode(const std::vector<std::int32_t>&) const override { return {}; }
    std::int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(std::int32_t) const override { return {}; }
    mutable std::vector<std::string> calls;
    mutable std::vector<std::size_t> budgets;
};

void test_instruction() {
    const TokenizerProbe tokenizer;
    const auto tokens = instruction_ids(tokenizer, "Don't change the sign ‘猫’. Say \"HI\".");
    require(tokens.size() == 10, "the per-piece tokenizer must be called for each quoted glyph");
    const std::vector<std::string> expected{
        "Don't change the sign ", "‘", "猫", "’", ". Say ", "\"", "H", "I", "\"", "."};
    require(tokenizer.calls == expected, "quoted UTF-8 glyphs and surrounding spans");
    for (std::size_t i = 0; i < expected.size(); ++i)
        require(tokenizer.budgets[i] == kInstructionLength - i,
                "subsequent spans must consume the remaining token budget");
}

void test_indices() {
    constexpr int height = 2, width = 4;
    std::vector<float> input(16 * height * width);
    std::iota(input.begin(), input.end(), 0.0F);
    const auto packed = pack_latents(input, height, width);
    require(packed[0] == 0 && packed[1] == 1 && packed[2] == 4 && packed[3] == 5 &&
                packed[4] == 8 && packed[64] == 2,
            "packed layout must be [patch row, patch column, channel, subrow, subcolumn]");
    require(unpack_latents(packed, height, width) == input, "unpack must invert the layout");
}

void test_padding_positions() {
    const TokenizerProbe tokenizer;
    const auto geometry = checked_geometry(1024, 1024);
    const PromptTemplate format{{7, 151652}, {8}};
    const auto inputs = prepare_prompt(tokenizer, geometry, format, "");
    const auto first_pad = format.prefix.size() + geometry.vision_tokens() + 1;
    const auto length = static_cast<std::size_t>(format.length(geometry));
    for (std::size_t row = first_pad; row < first_pad + kInstructionLength; ++row) {
        require(inputs.mask[row * length + row] < 0, "padding keys must be masked");
        for (std::size_t channel = 0; channel < 128; ++channel)
            require(inputs.sine[row * 128 + channel] == 0.0F &&
                        inputs.cosine[row * 128 + channel] == 1.0F,
                    "padding query rotary position must be zero");
    }
    const auto suffix_pos = format.prefix.size() + geometry.vision_width / 28 + 1;
    require(std::abs(inputs.sine[(length - 1) * 128] - std::sin(static_cast<float>(suffix_pos))) <
                1e-6F,
            "suffix positions must resume after real tokens");
}

void test_source_aspect() {
    std::vector<std::uint8_t> pixels(3 * 2 * 3);
    const trtmc::internal::ImageView source{
        pixels.data(), pixels.size(), 3, 2, 3, trtmc::internal::ImageFormat::UInt8};
    try {
        (void)prepare_image(source, checked_geometry(1024, 1024));
    } catch (const std::invalid_argument&) {
        return;
    }
    require(false, "an incompatible bundle profile must not stretch the source");
}

void test_sampling() {
    const auto sigmas = schedule(3, 4096);
    require(sigmas.size() == 4 && sigmas.front() == 1.0F && sigmas.back() == 0.0F &&
                std::abs(sigmas[1] - 0.86332047F) < 1e-7F &&
                std::abs(sigmas[2] - 0.61226732F) < 1e-7F,
            "flow sigmas must follow the resolution-dependent exponential schedule");
    require(euler_step(1.0F, 4.0F, 1.0F, 0.25F) == -2.0F, "Euler update direction");
    require(round_bf16(1.00390625F) == 1.0F && round_bf16(1.01171875F) == 1.015625F,
            "BF16 ties must round to nearest even");
    const auto pos = round_bf16(2.0e38F);
    const auto neg = -pos;
    const auto expected = round_bf16(static_cast<float>(
        std::fma(static_cast<double>(pos) - neg, static_cast<double>(1.01F), neg)));
    require(std::isfinite(expected) && guided_velocity(pos, neg, 1.01F) == expected,
            "guidance subtraction must avoid transient overflow for otherwise representable BF16 "
            "output");
}

} // namespace

int main() {
    test_instruction();
    test_indices();
    test_sampling();
    test_source_aspect();
    test_padding_positions();
}
