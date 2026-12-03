/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/nfc.h"
#include "families/joyimage/runtime/sampling.h"
#include "families/joyimage/runtime/source_image.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using trtmc::internal::ImageFormat;
using trtmc::joyimage::bf16;
using trtmc::joyimage::flow_sigmas;
using trtmc::joyimage::guide;
using trtmc::joyimage::normalize_nfc;
using trtmc::joyimage::prepare_image;

namespace {

void check(bool pass, const char* message) {
    if (!pass)
        throw std::runtime_error(message);
}

void test_nfc_composes_checkpoint_prompt_text() {
    check(normalize_nfc(u8"cafe\u0301") == u8"café", "NFC did not compose a decomposed prompt");
    check(normalize_nfc(u8"\u1100\u1161\u11a8") == u8"각", "NFC did not compose Hangul");
    check(normalize_nfc(u8"\U000113C2\U000113C2") == u8"\U000113C2\U000113C2",
          "NFC must preserve text outside the reference tokenizer's Unicode version");
    check(normalize_nfc(u8"x\u0301\u0323") == u8"x\u0323\u0301",
          "NFC did not order consecutive combining marks");
    bool rejected = false;
    try {
        (void)normalize_nfc("\xc3"
                            "A");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "NFC accepted ill-formed UTF-8");
}

void test_guidance_norm_avoids_overflow_and_is_per_pixel() {
    const auto large = bf16(3.0e20F);
    std::vector<float> conditional{large, 3.0F, 0.0F, 4.0F};
    const std::vector<float> unconditional{0.0F, 3.0F, -large, 4.0F};
    guide(conditional, unconditional, 2, 2.0);
    const auto expected = bf16(static_cast<float>(static_cast<double>(large) / std::sqrt(1.25)));
    check(conditional[0] == expected && conditional[2] == expected * 0.5F,
          "large BF16 guidance lost its channel-vector norm");
    check(conditional[1] == 3.0F && conditional[3] == 4.0F,
          "guidance used the wrong CHW channel axis");
}

void test_guidance_subtracts_before_rounding() {
    std::vector<float> conditional{256.0F, 0.0F};
    const std::vector<float> unconditional{1.0F, -16.0F};
    guide(conditional, unconditional, 1, 4.0);
    const auto norm = std::hypot(1021.0, 48.0);
    check(conditional[1] == bf16(static_cast<float>((48.0 * 256.0) / norm)),
          "guidance rounded before its norm rescaling");
}

void test_shifted_schedule() {
    const auto sigmas = flow_sigmas(3, 1000, 1.5);
    check(sigmas.size() == 4 && sigmas[0] == 1.0F && sigmas[3] == 0.0F,
          "invalid FlowMatch endpoints");
    check(std::abs(sigmas[1] - 0.6007193F) < 1.0e-6F &&
              std::abs(sigmas[2] - 0.002247752F) < 1.0e-6F,
          "invalid shift of the training sigma endpoint");
    check(flow_sigmas(1, 1000, 1.5) == std::vector<float>{1.0F, 0.0F},
          "a one-step schedule must run from one to zero");
    check(flow_sigmas(1, 1000, 1e-20) == std::vector<float>{1.0F, 0.0F},
          "small shift must preserve the one-step endpoints");
    bool rejected = false;
    try {
        (void)flow_sigmas(1001, 1000, 1.5);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "the schedule accepted more inference steps than training steps");
}

void test_center_crop_and_bf16_image_normalization() {
    const std::array<std::uint8_t, 12> input{0, 7, 33, 11, 63, 127, 21, 95, 201, 255, 255, 255};
    const auto result =
        prepare_image({input.data(), input.size(), 1, 4, 3, ImageFormat::UInt8}, 1, 2);
    const std::array<float, 6> expected{11, 21, 63, 95, 127, 201};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto v = expected[i];
        check(std::abs(result.conditioner_chw[i] - (v / 127.5F - 1.0F)) < 1.0e-6F,
              "conditioner did not receive the center-cropped CHW image");
        check(result.vae_chw[i] == bf16(bf16(v / 127.5F) - 1.0F),
              "VAE did not receive the reference BF16 pixel normalization");
    }
}

void test_float_image_resize_matches_pillow() {
    std::array<float, 9 * 5 * 3> source{};
    for (std::size_t i = 0; i < 45; ++i) {
        source[i * 3] = static_cast<float>(29 * i % 256) / 255.0F;
        source[i * 3 + 1] = static_cast<float>(73 * i % 256) / 255.0F;
        source[i * 3 + 2] = static_cast<float>(101 * i % 256) / 255.0F;
    }
    const auto result = prepare_image(
        {source.data(), source.size() * sizeof(float), 5, 9, 3, ImageFormat::Float32}, 3, 3);
    // Pillow RGB bilinear 9x5 -> 6x3, then crop (1, 0, 4, 3), HWC bytes.
    const std::array<int, 27> expected{
        54,  119, 151, 95, 139, 110, 141, 143, 161, 62,  145, 152, 103, 165,
        130, 149, 139, 95, 70,  156, 155, 111, 111, 150, 157, 135, 108,
    };
    for (std::size_t i = 0; i < 9; ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const auto pixel = static_cast<float>(expected[i * 3 + c]);
            check(std::abs(result.conditioner_chw[c * 9 + i] - (pixel / 127.5F - 1.0F)) < 1e-6F,
                  "native Float32 source resample disagrees with Pillow");
        }
}

void test_tall_downscale_matches_pillow_pass_order() {
    std::array<std::uint8_t, 7 * 19 * 3> source{};
    for (std::size_t i = 0; i < 7 * 19; ++i) {
        source[3 * i] = static_cast<std::uint8_t>(29 * i % 256);
        source[3 * i + 1] = static_cast<std::uint8_t>(73 * i % 256);
        source[3 * i + 2] = static_cast<std::uint8_t>(101 * i % 256);
    }
    const auto result =
        prepare_image({source.data(), source.size(), 19, 7, 3, ImageFormat::UInt8}, 4, 3);
    // Pillow 13.0, 7x19 -> 3x9, crop x=0 and y=2. Horizontal-first gives 128.
    const auto first_blue = result.conditioner_chw[2 * 4 * 3];
    check(std::abs(first_blue - (127.0F / 127.5F - 1.0F)) < 1e-6F,
          "tall downscale rounded the horizontal pass first");
}

} // namespace

int main() {
    test_nfc_composes_checkpoint_prompt_text();
    test_guidance_norm_avoids_overflow_and_is_per_pixel();
    test_guidance_subtracts_before_rounding();
    test_shifted_schedule();
    test_center_crop_and_bf16_image_normalization();
    test_float_image_resize_matches_pillow();
    test_tall_downscale_matches_pillow_pass_order();
}
