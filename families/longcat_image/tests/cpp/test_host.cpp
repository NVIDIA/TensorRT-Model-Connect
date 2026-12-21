/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_image/runtime/conditioning.h"
#include "families/longcat_image/runtime/json_config.h"
#include "families/longcat_image/runtime/resample.h"
#include "families/longcat_image/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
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
    const TokenizerProbe chained;
    (void)instruction_ids(chained, "Write 'rock'n'roll'.");
    const std::vector<std::string> pieces{"Write ", "'", "r", "o", "c",
                                          "k",      "'", "n", "'", "roll'."};
    require(chained.calls == pieces, "contraction shielding must consume non-overlapping words");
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
        require(inputs.mask[(length - 1) * length + row] < 0,
                "suffix queries must exclude padding keys");
        for (std::size_t channel = 0; channel < 128; ++channel)
            require(inputs.sine[row * 128 + channel] == 0.0F &&
                        inputs.cosine[row * 128 + channel] == 1.0F,
                    "padding query rotary position must be zero");
    }
    require(inputs.mask[(length - 1) * length + first_pad - 1] == 0.0F,
            "suffix queries must retain neighboring valid keys");
    const auto suffix_pos = format.prefix.size() + geometry.vision_width / 28 + 1;
    require(std::abs(inputs.sine[(length - 1) * 128] - std::sin(static_cast<float>(suffix_pos))) <
                1e-6F,
            "suffix positions must resume after real tokens");
}

void test_json_bytes() {
    std::string malformed = "{}";
    malformed.push_back('\0');
    malformed += "invalid";
    bool rejected = false;
    try {
        (void)parse_unique_json(malformed);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "raw NUL must not hide trailing JSON data");
    require(parse_unique_json(R"({"data":"\u0000"})").at("data").get<std::string>() ==
                std::string(1, '\0'),
            "escaped NUL must remain valid JSON");
}

void test_resize_axes() {
    const auto rgb = [](const std::vector<std::uint8_t>& gray) {
        std::vector<std::uint8_t> image;
        for (const auto pixel : gray)
            image.insert(image.end(), 3, pixel);
        return image;
    };
    const auto input = rgb({0, 64, 192, 255, 31, 211, 96, 144, 200, 20, 145, 60});
    require(pillow_lanczos_resize_rgb(input, 3, 4, 3, 4) == input &&
                torch_aa_bicubic_resize_rgb(input, 3, 4, 3, 4) == input,
            "identity resizes must preserve the source");
    // Reference uint8 pixels from Pillow Lanczos and Torch antialiased bicubic.
    require(pillow_lanczos_resize_rgb(input, 3, 4, 3, 2) == rgb({39, 217, 116, 139, 118, 84}) &&
                torch_aa_bicubic_resize_rgb(input, 3, 4, 3, 2) == rgb({43, 213, 117, 134, 116, 89}),
            "horizontal resize must match the reference");
    require(pillow_lanczos_resize_rgb(input, 3, 4, 2, 4) ==
                    rgb({0, 129, 155, 223, 144, 97, 121, 81}) &&
                torch_aa_bicubic_resize_rgb(input, 3, 4, 2, 4) ==
                    rgb({4, 123, 156, 220, 142, 93, 124, 85}),
            "vertical resize must match the reference");
    require(pillow_lanczos_resize_rgb(input, 3, 4, 2, 2) == rgb({66, 194, 123, 97}) &&
                torch_aa_bicubic_resize_rgb(input, 3, 4, 2, 2) == rgb({69, 187, 119, 102}),
            "two-pass resize must match the reference");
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

void test_wide_and_tall_bundles() {
    const auto wide = checked_geometry(512, 2048);
    const auto tall = checked_geometry(2048, 512);
    validate_vision_dimensions(wide, 252, 1036);
    validate_vision_dimensions(tall, 1036, 252);
}

nlohmann::json small_bytelevel_tokenizer() {
    using nlohmann::json;
    auto vocab = json::object();
    int extended = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (33 <= byte && byte <= 126) || (161 <= byte && byte <= 172) || byte >= 174;
        const auto ch = direct ? byte : extended++;
        const auto key = ch < 128 ? std::string(1, static_cast<char>(ch))
                                  : std::string{static_cast<char>(0xc0 | (ch >> 6)),
                                                static_cast<char>(0x80 | (ch & 0x3f))};
        vocab[key] = byte;
    }
    const auto bytelevel = json{{"type", "ByteLevel"},
                                {"add_prefix_space", false},
                                {"trim_offsets", false},
                                {"use_regex", false}};
    const auto split = json{
        {"type", "Split"},
        {"behavior", "Isolated"},
        {"invert", false},
        {"pattern",
         {{"Regex",
           R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re"}}},
    };
    return {{"version", "1.0"},
            {"normalizer", {{"type", "NFC"}}},
            {"pre_tokenizer",
             {{"type", "Sequence"}, {"pretokenizers", json::array({split, bytelevel})}}},
            {"decoder", bytelevel},
            {"post_processor", bytelevel},
            {"model", {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", json::array()}}}};
}

void test_native_tokenizer_fields() {
    const auto valid = small_bytelevel_tokenizer();
    const auto load = [](const nlohmann::json& json) {
        const auto document = json.dump();
        return CreateBpeTokenizer(document.data(), document.size(), false, kVocabularySize);
    };
    require(load(valid)->encode("ABCD", 2) == std::vector<std::int32_t>({65, 66}),
            "native tokenizer should honor the requested budget");
    const auto duplicate = std::string("{\"version\":\"0.9\",") + valid.dump().substr(1);
    bool rejected_duplicate = false;
    try {
        (void)CreateBpeTokenizer(duplicate.data(), duplicate.size(), false, kVocabularySize);
    } catch (const std::runtime_error&) {
        rejected_duplicate = true;
    }
    require(rejected_duplicate, "native tokenizer must reject duplicate JSON keys");
    auto no_version = valid;
    no_version.erase("version");
    require(static_cast<bool>(load(no_version)),
            "omitted tokenizer version is allowed by the reference");

    using namespace nlohmann::literals;
    const std::vector<nlohmann::json::json_pointer> required{
        "/version"_json_pointer,
        "/pre_tokenizer/pretokenizers/0/invert"_json_pointer,
        "/pre_tokenizer/pretokenizers/1/trim_offsets"_json_pointer,
        "/decoder/trim_offsets"_json_pointer,
        "/post_processor/add_prefix_space"_json_pointer,
    };
    for (const auto& path : required) {
        auto broken = valid;
        broken[path] = nullptr;
        bool rejected = false;
        try {
            (void)load(broken);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "native tokenizer must reject null required fields");
    }
}

void test_decoder_latent_bounds() {
    require(decode_latent(0.0F) == round_bf16(kVaeShift), "decoder shift must be preserved");
    for (const auto value : {2e38F, -2e38F}) {
        bool rejected = false;
        try {
            (void)decode_latent(value);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "finite latents that overflow inverse scaling must be rejected");
    }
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
    require(guided_velocity(1.0F, 0.00390625F, 4.5F) == 4.46875F,
            "finite CFG must preserve reference BF16 rounding boundaries");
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
    test_json_bytes();
    test_resize_axes();
    test_indices();
    test_sampling();
    test_decoder_latent_bounds();
    test_source_aspect();
    test_padding_positions();
    test_native_tokenizer_fields();
    test_wide_and_tall_bundles();
}
