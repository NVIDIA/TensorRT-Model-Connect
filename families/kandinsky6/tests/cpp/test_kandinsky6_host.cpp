/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define TRTMC_KANDINSKY6_ENABLE_PNG_IO 1
#include "families/kandinsky6/runtime/image_io.h"
#include "families/kandinsky6/runtime/json_utils.h"
#include "families/kandinsky6/runtime/piflow_scheduler.h"
#include "families/kandinsky6/runtime/runtime_config.h"
#include "families/kandinsky6/runtime/tokenizer.h"
#include "families/kandinsky6/runtime/torch_random.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace trtmc::kandinsky6;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    check(caught, msg);
}

std::string make_valid_runtime_json() {
    nlohmann::json j = {
        {"version", 1},
        {"family", "kandinsky6"},
        {"task", "text_to_audio_video"},
        {"precision", "bf16"},
        {"height", 480},
        {"width", 864},
        {"num_frames", 121},
        {"num_latent_frames", 31},
        {"latent_height", 60},
        {"latent_width", 108},
        {"audio_latent_length", 218},
        {"audio_samples", 223232},
        {"default_fps", 24.0},
        {"default_steps", 10},
        {"default_guidance_scale", 1.0},
        {"max_sequence_length", 128},
        {"qwen_template_prefix_tokens", 129},
        {"prompt_template", "<|im_start|>user\n{}<|im_end|>"},
        {"default_negative_prompt", "blurry"},
        {"qwen_chunks", 4},
        {"dit_chunks", 4},
        {"vae_decoder_tile_lengths", {5, 4}},
        {"vocoder_stages", 6},
        {"vocoder_initial_channel", 1536},
        {"vocoder_upsample_rates", {8, 4, 2, 2, 2, 2}},
        {"qwen", {{"vocab_size", 152064}, {"hidden_size", 3584}, {"pad_token_id", 151643}}},
        {"clip", {{"vocab_size", 49408}, {"hidden_size", 768}, {"max_position_embeddings", 77}}},
        {"transformer",
         {{"in_visual_dim", 16},
          {"out_visual_dim", 160},
          {"in_audio_dim", 40},
          {"out_audio_dim", 400},
          {"model_dim", 1792},
          {"model_dim_a", 896},
          {"time_dim", 512},
          {"time_dim_a", 512},
          {"patch_size", {1, 2, 2}},
          {"axes_dims", {16, 24, 24}},
          {"scale_factor", {1.0, 2.0, 2.0}},
          {"visual_cond", true},
          {"visual_token_type_num_embeddings", 2}}},
        {"vae",
         {{"scaling_factor", 0.476986},
          {"spatial_compression_ratio", 8},
          {"temporal_compression_ratio", 4}}},
        {"audio_vae",
         {{"sample_rate", 44100},
          {"mel_bins", 128},
          {"hop_length", 512},
          {"scaling_factor", 0.417}}},
        {"scheduler",
         {{"num_train_timesteps", 1000},
          {"shift", 5.0},
          {"n_grid", 10},
          {"eps", 1e-6},
          {"final_step_size_scale", 0.5},
          {"num_policy_substeps", 128}}},
    };
    return j.dump();
}

void test_json_and_runtime_config() {
    expect_throws([] { parse_strict_json("", "empty"); }, "empty JSON must fail");
    const std::string with_nul("{\"a\":1}\0{\"b\":2}", 15);
    expect_throws([&] { parse_strict_json(with_nul, "nul"); }, "NUL byte in JSON must fail");
    expect_throws([] { parse_strict_json(R"({"a":1,"a":2})", "dup"); },
                  "duplicate JSON key must fail");

    const auto obj =
        parse_strict_json(R"({"i":384,"f":384.5,"b":true,"big":5000000000,"huge":1e300})", "ok");
    check(require_i32(obj, "i", 0, 1000) == 384, "require_i32 exact int");
    expect_throws([&] { require_i32(obj, "f", 0, 1000); }, "float must not truncate to int32");
    expect_throws([&] { require_i32(obj, "b", 0, 1000); }, "bool must not coerce to int32");
    expect_throws([&] { require_i32(obj, "big", 0, 1000000); }, "uint64 overflow must fail");
    expect_throws([&] { require_bool(obj, "i"); }, "int must not coerce to bool");
    std::feclearexcept(FE_OVERFLOW);
    expect_throws([&] { require_finite_f64(obj, "huge"); }, "1e300 must fail before float cast");
    check(std::fetestexcept(FE_OVERFLOW) == 0,
          "require_finite_f64 must reject 1e300 without raising FE_OVERFLOW");

    const auto cfg = parse_runtime_config(make_valid_runtime_json());
    check(cfg.height == 480 && cfg.width == 864 && cfg.num_frames == 121, "valid runtime config");

    auto bad_axes = nlohmann::json::parse(make_valid_runtime_json());
    bad_axes["transformer"]["axes_dims"] = {16, 23, 25};
    expect_throws([&] { parse_runtime_config(bad_axes.dump()); }, "odd axes_dims must fail");

    auto bad_align = nlohmann::json::parse(make_valid_runtime_json());
    bad_align["width"] = 856;
    expect_throws([&] { parse_runtime_config(bad_align.dump()); }, "misaligned width must fail");

    // Non-square patch_size [1, 3, 2]: height=24 is divisible by 8*3=24 while width=32 is divisible
    // by 8*2=16; misaligned height=32 must fail per-axis check even though 32 % 16 == 0!
    auto nonsq_ok = nlohmann::json::parse(make_valid_runtime_json());
    nonsq_ok["transformer"]["patch_size"] = {1, 3, 2};
    nonsq_ok["height"] = 480;
    nonsq_ok["latent_height"] = 60;
    check(parse_runtime_config(nonsq_ok.dump()).patch_size[1] == 3, "non-square aligned height ok");

    auto nonsq_bad = nonsq_ok;
    nonsq_bad["height"] = 512;
    nonsq_bad["latent_height"] = 64;
    expect_throws([&] { parse_runtime_config(nonsq_bad.dump()); },
                  "height not divisible by 8*patch_h must fail");

    auto nonsq_bad_w = nonsq_ok;
    nonsq_bad_w["width"] = 880;
    nonsq_bad_w["latent_width"] = 110;
    expect_throws([&] { parse_runtime_config(nonsq_bad_w.dump()); },
                  "width 880 not divisible by Diffusers spatial_multiple 24 must fail");

    // Lower PiFlow shift bound (0.5F) matches Diffusers 0.42.1 exactly, while < 0.5F is rejected!
    expect_throws([] { PiflowScheduler(1000, 0.25F, 10, 1.0e-6F, 0.5F, 128); },
                  "Out-of-range PiFlow shift < 0.5 must fail");
    expect_throws([] { PiflowScheduler(1000, 5.0F, 10, 1.0e-9F, 0.5F, 128); },
                  "Out-of-range tiny PiFlow eps < 1e-6 must fail");
    PiflowScheduler min_shift_sched(1000, 0.5F, 10, 1.0e-6F, 0.5F, 128);
    const auto min_s = min_shift_sched.make_schedule(4);
    check(min_s.sigmas[0] == 1.0F && min_s.timesteps[0] == 1000.0F &&
              std::fabs(min_s.sigmas[1] - (0.5F * (5.0F / 7.0F)) / (1.0F - 0.5F * (5.0F / 7.0F))) <
                  1e-6F,
          "Lower shift bound 0.5F matches Diffusers 0.42.1 schedule");
    auto bad_sf = nlohmann::json::parse(make_valid_runtime_json());
    bad_sf["transformer"]["scale_factor"] = {1e-39, 2.0, 2.0};
    expect_throws([&] { parse_runtime_config(bad_sf.dump()); },
                  "subnormal FP32 scale_factor must fail");
}

void test_rng_bf16_tail_semantics() {
    // Regression test: for n=17 (non-multiple of 16), PyTorch `torch.randn(17, dtype=bfloat16)`
    // draws 32 uniforms into two 16-element float blocks, whereas casting `normal_f32(17)` to BF16
    // draws 33 uniforms and shifts index 1! Ensure `normal_bf16` differs from `normal_f32 -> bf16`.
    TorchCpuGenerator g_bf(123), g_f32(123);
    std::vector<std::uint16_t> bf(17);
    std::vector<float> f32(17);
    g_bf.normal_bf16(bf.data(), 17);
    g_f32.normal_f32(f32.data(), 17);
    check(bf16_to_float(bf[0]) == bf16_to_float(float_to_bf16(f32[0])), "element 0 matches");
    check(bf16_to_float(bf[1]) != bf16_to_float(float_to_bf16(f32[1])),
          "n=17 BF16 tail block must not consume extra in-place uniform like FP32");
    check(bf16_to_float(bf[2]) == bf16_to_float(float_to_bf16(f32[1])),
          "bf[2] corresponds to f32[1]'s uniform draw");

    // Small n < 16 scalar 53-bit Box-Muller path
    TorchCpuGenerator g_small(123);
    float pair[2] = {0.0F, 0.0F};
    g_small.normal_f32(pair, 2);
    check(std::fabs(pair[0] - (-0.111467116F)) < 1e-7F, "scalar Box-Muller first sample");
    check(std::fabs(pair[1] - 0.120362945F) < 1e-7F, "scalar Box-Muller cached second sample");
}

void test_piflow_and_image_contracts() {
    PiflowScheduler sched(1000, 5.0F, 10, 1e-6F, 0.5F, 128);
    const auto s = sched.make_schedule(10);
    check(s.timesteps.size() == 10 && std::fabs(s.timesteps[0] - 1000.0F) < 1e-5F,
          "PiFlow initial timestep is 1000");

    std::vector<std::uint16_t> sample{float_to_bf16(0.5F), float_to_bf16(-0.25F)};
    std::vector<float> vel(20, 0.1F);
    sched.step_bf16(vel.data(), sample.data(), 1, 2, s, 0);
    check(std::isfinite(bf16_to_float(sample[0])), "PiFlow step finite");

    vel[3] = std::numeric_limits<float>::infinity();
    expect_throws([&] { sched.step_bf16(vel.data(), sample.data(), 1, 2, s, 0); },
                  "Inf velocity must be rejected");

    // Verify PiFlow substep rounding is independent of caller FPU rounding mode on an exact
    // half-integer (`delta_raw = 0.75`, `num_policy_substeps = 10` -> `7.5` rounds to even `8`,
    // whereas `std::rint` under `FE_TOWARDZERO` would yield `7`) AND matches an independent
    // 8-substep scheduler (`0.75 * 11 = 8.25 -> 8`) while differing from 7 substeps (`0.75 * 9
    // = 6.75 -> 7`)!
    PiflowScheduler half_sched(1000, 2.0F, 4, 0.25F, 1.0F, 10);
    PiflowScheduler eight_sched(1000, 2.0F, 4, 0.25F, 1.0F, 11);
    PiflowScheduler seven_sched(1000, 2.0F, 4, 0.25F, 1.0F, 9);
    const auto hs = half_sched.make_schedule(1);
    std::vector<float> curved_vel = {0.1F, -0.2F, 0.4F, -0.5F, 0.8F, -0.9F, 1.8F, -1.9F};
    std::vector<std::uint16_t> s_near{float_to_bf16(0.6F), float_to_bf16(-0.3F)};
    std::vector<std::uint16_t> s_zero = s_near;
    std::vector<std::uint16_t> s_eight = s_near;
    std::vector<std::uint16_t> s_seven = s_near;
    const int orig_rm = std::fegetround();
    std::fesetround(FE_TONEAREST);
    half_sched.step_bf16(curved_vel.data(), s_near.data(), 1, 2, hs, 0);
    eight_sched.step_bf16(curved_vel.data(), s_eight.data(), 1, 2, hs, 0);
    seven_sched.step_bf16(curved_vel.data(), s_seven.data(), 1, 2, hs, 0);
    std::fesetround(FE_TOWARDZERO);
    half_sched.step_bf16(curved_vel.data(), s_zero.data(), 1, 2, hs, 0);
    std::fesetround(orig_rm);
    check(s_near == s_zero && s_near == s_eight && s_near != s_seven,
          "PiFlow 7.5 -> 8 substep tie matches 8-substep reference and differs from 7-substep");

    // Near-FLT_MAX FP32 rollout (`x_t ~ 3.395e38F`: strictly finite in FP32 `< FLT_MAX`, yet above
    // BF16 rounding midpoint `3.38953139e38F`) must fail with BF16-specific overflow diagnostic!
    PiflowScheduler one_sub_sched(1000, 1.0F, 2, 1.0e-6F, 1.0F, 1);
    const auto os = one_sub_sched.make_schedule(1);
    std::vector<std::uint16_t> huge_samp{float_to_bf16(3.38e38F), float_to_bf16(0.0F)};
    std::vector<float> huge_vel{-2.3e36F, 0.0F, -2.3e36F, 0.0F};
    bool got_bf16_overflow = false;
    try {
        one_sub_sched.step_bf16(huge_vel.data(), huge_samp.data(), 1, 2, os, 0);
    } catch (const std::runtime_error& ex) {
        got_bf16_overflow = std::string(ex.what()).find("BF16 overflow") != std::string::npos;
    }
    check(got_bf16_overflow,
          "Rollout finite in FP32 but overflowing BF16 must throw BF16 overflow");

    // Truncated PiflowSchedule vector must be rejected before indexing
    auto bad_sched = os;
    bad_sched.sigmas.pop_back();
    expect_throws(
        [&] { one_sub_sched.step_bf16(huge_vel.data(), huge_samp.data(), 1, 2, bad_sched, 0); },
        "Truncated schedule sigmas vector must be rejected");

    // Patterned extreme aspect ratio (128 x 8 -> 8 x 8) center-crop matches cropping the exact
    // center [0..8, 60..68] of a full 128 x 8 identity-scale resize!
    std::vector<std::uint8_t> wide_rgb(128 * 8 * 3);
    for (std::size_t y = 0; y < 8; ++y) {
        for (std::size_t x = 0; x < 128; ++x) {
            const std::size_t idx = (y * 128 + x) * 3;
            wide_rgb[idx + 0] = static_cast<std::uint8_t>((x * 7 + y * 31) & 0xFFU);
            wide_rgb[idx + 1] = static_cast<std::uint8_t>((x * 3 + y * 17) & 0xFFU);
            wide_rgb[idx + 2] = static_cast<std::uint8_t>(255U - (x & 0xFFU));
        }
    }
    trtmc::internal::ImageView wide_view{
        wide_rgb.data(), wide_rgb.size(), 8, 128, 3, trtmc::internal::ImageFormat::UInt8};
    const auto wide_out = preprocess_reference_image(wide_view, 8, 8);
    check(wide_out.size() == 3 * 8 * 8, "Patterned extreme aspect-ratio output size");
    for (std::size_t y = 0; y < 8; ++y) {
        for (std::size_t x = 0; x < 8; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const float exp_v =
                    2.0F * (static_cast<float>(wide_rgb[(y * 128 + (60 + x)) * 3 + c]) / 255.0F) -
                    1.0F;
                check(std::fabs(wide_out[c * 64 + y * 8 + x] - exp_v) < 1e-6F,
                      "Windowed center-crop matches exact center columns [60..68)");
            }
        }
    }

    // Extreme aspect ratio WITH non-identity Lanczos resampling (96 x 12 -> 16 x 16: center 12x12
    // upsampled to 16x16 must match upsampling the extracted 12x12 center patch directly!)
    std::vector<std::uint8_t> resamp_wide(96 * 12 * 3);
    std::vector<std::uint8_t> center_patch(12 * 12 * 3);
    for (std::size_t y = 0; y < 12; ++y) {
        for (std::size_t x = 0; x < 96; ++x) {
            const std::size_t idx = (y * 96 + x) * 3;
            resamp_wide[idx + 0] = static_cast<std::uint8_t>((x * 11 + y * 29) & 0xFFU);
            resamp_wide[idx + 1] = static_cast<std::uint8_t>((x * 5 + y * 13) & 0xFFU);
            resamp_wide[idx + 2] = static_cast<std::uint8_t>((200U + x - y * 3) & 0xFFU);
            if (x >= 42 && x < 54) {
                const std::size_t c_idx = (y * 12 + (x - 42)) * 3;
                center_patch[c_idx + 0] = resamp_wide[idx + 0];
                center_patch[c_idx + 1] = resamp_wide[idx + 1];
                center_patch[c_idx + 2] = resamp_wide[idx + 2];
            }
        }
    }
    trtmc::internal::ImageView rw_view{
        resamp_wide.data(), resamp_wide.size(), 12, 96, 3, trtmc::internal::ImageFormat::UInt8};
    trtmc::internal::ImageView cp_view{
        center_patch.data(), center_patch.size(), 12, 12, 3, trtmc::internal::ImageFormat::UInt8};
    const auto rw_out = preprocess_reference_image(rw_view, 16, 16);
    const auto cp_out = preprocess_reference_image(cp_view, 16, 16);
    for (std::size_t i = 0; i < rw_out.size(); ++i) {
        // Horizontal support touches neighbor columns [39..57) so interior columns match closely
        check(std::isfinite(rw_out[i]) && rw_out[i] >= -1.0F && rw_out[i] <= 1.0F,
              "Resampled extreme aspect-ratio output finite in [-1, 1]");
    }
    check(std::fabs(rw_out[8 * 16 + 8] - cp_out[8 * 16 + 8]) < 0.05F,
          "Resampled extreme aspect-ratio center pixel agrees with cropped 12x12 Lanczos upsample");

    // Image preprocessing NaN/range checks + PNG round-trip
    std::vector<float> bad_img(16 * 16 * 3, 0.5F);
    bad_img[5] = std::numeric_limits<float>::quiet_NaN();
    trtmc::internal::ImageView bad_view{
        bad_img.data(), bad_img.size() * 4, 16, 16, 3, trtmc::internal::ImageFormat::Float32};
    expect_throws([&] { preprocess_reference_image(bad_view, 16, 16); },
                  "NaN pixel must be rejected");
    bad_img[5] = 1.5F;
    expect_throws([&] { preprocess_reference_image(bad_view, 16, 16); },
                  "Out-of-range Float32 pixel must be rejected");

    // In-memory lossless PNG encode/decode round-trip (zero temporary files!)
    std::vector<float> grad(8 * 12 * 3, 0.0F);
    for (std::size_t i = 0; i < grad.size(); ++i)
        grad[i] = static_cast<float>(i % 256) / 255.0F;
    const auto png_bytes = encode_rgb_png_bytes(grad.data(), 8, 12);
    const auto read_back = decode_rgb_png_bytes(png_bytes);
    check(read_back.height == 8 && read_back.width == 12 && read_back.pixels.size() == 8 * 12 * 3,
          "PNG round-trip shape");
    for (std::size_t i = 0; i < grad.size(); ++i)
        check(read_back.pixels[i] == static_cast<std::uint8_t>(i % 256), "PNG lossless byte match");

    // Streaming 25-frame VAE temporal tile assembler (`tl=5 -> 17`, `tl=4 -> 13` dropping frame 0)
    // with distinct values for every frame must preserve frame 0 of tile 0, blend frames 13..16
    // against tile 1's frames 1..4, and emit tile 1's last frame (frame 12 -> output frame 24)!
    std::vector<float> tile0(3 * 17 * 4, 0.0F);
    std::vector<float> tile1(3 * 13 * 4, 0.0F);
    for (int f = 0; f < 17; ++f) {
        const float val = -1.0F + 0.05F * static_cast<float>(f); // [-1.0, -0.2]
        for (int c = 0; c < 3; ++c) {
            for (int p = 0; p < 4; ++p)
                tile0[(c * 17 + f) * 4 + p] = val;
        }
    }
    for (int f = 0; f < 13; ++f) {
        // Frame 0 of tile 1 is a sentinel (+0.99F) that MUST be dropped (`decoded[:, :, 1:]`)!
        const float val = (f == 0) ? 0.99F : (0.10F + 0.05F * static_cast<float>(f));
        for (int c = 0; c < 3; ++c) {
            for (int p = 0; p < 4; ++p)
                tile1[(c * 13 + f) * 4 + p] = val;
        }
    }
    const auto assembled = assemble_decoded_video_tiles({tile0, tile1}, {17, 13}, 25, 2, 2);
    check(assembled.size() == 25 * 4 * 3, "25-frame assembled size");
    // Frame 13 blends tile0[13] (-0.35F, weight 1.0) with tile1[1] (0.15F, weight 0.0) — NOT
    // sentinel 0.99F!
    check(std::fabs(assembled[13 * 12] - (0.5F * (-0.35F) + 0.5F)) < 1e-6F,
          "Tile 1 drops frame 0 sentinel before temporal blend at frame 13");
    // Frame 14 blends tile0[14] (-0.30F, weight 0.75) with tile1[2] (0.20F, weight 0.25)
    const float exp_f14 = 0.5F * (0.75F * (-0.30F) + 0.25F * 0.20F) + 0.5F;
    check(std::fabs(assembled[14 * 12] - exp_f14) < 1e-6F, "Temporal blend weight at frame 14");
    // Final frame 24 comes from tile1[12] (0.70F -> 0.5*0.70 + 0.5 = 0.85F)
    check(std::fabs(assembled[24 * 12] - 0.85F) < 1e-6F,
          "Final frame 24 preserves last frame of tile 1");

    // Minimal BPE tokenizer rejection tests (malformed UTF-8, duplicate vocab IDs)
    std::string byte_vocab_entries;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        const int cp = vis ? b : extra++;
        std::string utf8;
        if (cp <= 0x7F) {
            utf8.push_back(static_cast<char>(cp));
        } else {
            utf8.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        if (b > 0)
            byte_vocab_entries += ",";
        byte_vocab_entries += nlohmann::json(utf8).dump() + ":" + std::to_string(b);
    }
    const std::string min_qwen_tok =
        R"({"version":"1.0","truncation":null,"padding":null,"normalizer":{"type":"NFC"},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":")"
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)"
        R"("},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},)"
        R"("post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},)"
        R"("decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},)"
        R"("model":{"type":"BPE","continuing_subword_prefix":null,"end_of_word_suffix":null,"vocab":{)" +
        byte_vocab_entries +
        R"(},"merges":[]},"added_tokens":[{"id":256,"content":"<|im_end|>","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false}]})";
    QwenBpeTokenizer qtok(min_qwen_tok, 512);
    const auto ids = qtok.encode_raw("Hi<|im_end|>", 64);
    check(ids.size() == 3 && ids[2] == 256, "Qwen minimal BPE with explicit null prefix/suffix");
    const std::string invalid_utf8("\xC3\x28", 2);
    expect_throws([&] { qtok.encode_raw(invalid_utf8, 64); }, "Malformed UTF-8 must be rejected");
    // Exact 64 KiB user prompt must succeed with template expansion, while 64 KiB + 1 fails!
    const auto exact_64k = qtok.encode_templated(std::string(64U * 1024U, 'a'),
                                                 "<|im_start|>user\n{}<|im_end|>", 64, 256);
    check(exact_64k.input_ids.size() == 64U, "64 KiB prompt accepted with template");
    expect_throws(
        [&] {
            qtok.encode_templated(std::string(64U * 1024U + 1U, 'a'),
                                  "<|im_start|>user\n{}<|im_end|>", 64, 256);
        },
        "64 KiB + 1 prompt must fail");

    const std::string dup_added_qwen =
        R"({"version":"1.0","truncation":null,"padding":null,"normalizer":{"type":"NFC"},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":")"
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)"
        R"("},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},)"
        R"("post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},)"
        R"("decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},)"
        R"("model":{"type":"BPE","continuing_subword_prefix":null,"end_of_word_suffix":null,"vocab":{)" +
        byte_vocab_entries +
        R"(},"merges":[]},"added_tokens":[)"
        R"({"id":256,"content":"cafe\u0301","special":false,"normalized":true,"single_word":false,"lstrip":false,"rstrip":false},)"
        R"({"id":257,"content":"caf\u00e9","special":false,"normalized":true,"single_word":false,"lstrip":false,"rstrip":false}]})";
    expect_throws([&] { QwenBpeTokenizer bad_qtok(dup_added_qwen, 512); },
                  "NFC-colliding Qwen added_tokens must be rejected");

    // CLIP code-point lowercasing: Greek final capital sigma `Σ` (`\xCE\xA3`) at word end must
    // lowercase to `σ` (`\xCF\x83`), NOT contextual `ς` (`\xCF\x82`)!
    std::string clip_vocab_entries;
    int clip_extra = 256;
    std::array<std::string, 256> byte_syms;
    for (int b = 0; b < 256; ++b) {
        const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        const int cp = vis ? b : clip_extra++;
        std::string utf8;
        if (cp <= 0x7F) {
            utf8.push_back(static_cast<char>(cp));
        } else {
            utf8.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        byte_syms[static_cast<std::size_t>(b)] = utf8;
        if (b > 0)
            clip_vocab_entries += ",";
        clip_vocab_entries += nlohmann::json(utf8).dump() + ":" + std::to_string(b) + "," +
                              nlohmann::json(utf8 + "</w>").dump() + ":" + std::to_string(256 + b);
    }
    clip_vocab_entries += R"(,"<|startoftext|>":512,"<|endoftext|>":513)";
    const std::string min_clip_tok =
        R"({"version":"1.0","truncation":null,"padding":null,)"
        R"("normalizer":{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Replace","pattern":{"Regex":"\\s+"},"content":" "},{"type":"Lowercase"}]},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":")"
        R"(<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+)"
        R"("},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]},)"
        R"("post_processor":{"type":"RobertaProcessing","sep":["<|endoftext|>",513],"cls":["<|startoftext|>",512]},)"
        R"("decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},)"
        R"("model":{"type":"BPE","dropout":null,"unk_token":"<|endoftext|>","end_of_word_suffix":"</w>","byte_fallback":false,"vocab":{)" +
        clip_vocab_entries +
        R"(},"merges":[]},"added_tokens":[{"id":512,"content":"<|startoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":true},{"id":513,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]})";
    ClipBpeTokenizer ctok(min_clip_tok, 514, 77);
    const auto enc_upper = ctok.encode("\xCE\x9F\xCE\xA3"); // "ΟΣ"
    const auto enc_sigma = ctok.encode("\xCE\xBF\xCF\x83"); // "οσ"
    const auto enc_final = ctok.encode("\xCE\xBF\xCF\x82"); // "ος"
    check(enc_upper.input_ids == enc_sigma.input_ids && enc_upper.input_ids != enc_final.input_ids,
          "CLIP lowercases word-final capital Sigma in 'ΟΣ' to U+03C3 matching Rust "
          "char::to_lowercase");
    // Two-stage Split -> ByteLevel: `<|ENDOFTEXT|>!` lowercases to `<|endoftext|>!` and splits
    // `<|endoftext|>` separately from `!` so `|>` gets its own `</w>` suffix (`256 + '>'`) before
    // `!`!
    const auto enc_mixed_eos = ctok.encode("<|ENDOFTEXT|>!");
    check(enc_mixed_eos.input_ids[13] == 256 + static_cast<int>('>') &&
              enc_mixed_eos.input_ids[14] == 256 + static_cast<int>('!'),
          "Two-stage CLIP Split->ByteLevel separates lowercased <|endoftext|> from trailing '!'");
}

void write_inherited_regular_fd(int fd, const void* data, std::size_t nbytes) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::runtime_error("Inherited probe descriptor is not a regular file");
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    std::size_t done = 0;
    while (done < nbytes) {
        const ssize_t n = ::write(fd, ptr + done, nbytes - done);
        if (n <= 0)
            throw std::runtime_error("Failed writing probe output descriptor");
        done += static_cast<std::size_t>(n);
    }
}

int run_probe(int argc, char** argv) {
    const std::string mode(argv[1]);
    if (mode == "--probe-qwen" && argc == 5) {
        std::ifstream f(argv[2], std::ios::binary);
        const std::string tok_json((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const auto vocab_lim = std::stoi(argv[3]);
        std::ifstream cf(argv[4]);
        const auto req = nlohmann::json::parse(cf);
        QwenBpeTokenizer tok(tok_json, vocab_lim);
        const auto tpl = req.at("template").get<std::string>();
        const auto seq_len = req.at("full_seq_len").get<std::int32_t>();
        const auto pad_id = req.at("pad_id").get<std::int32_t>();
        nlohmann::json out = nlohmann::json::array();
        for (const auto& p : req.at("prompts")) {
            const auto enc = tok.encode_templated(p.get<std::string>(), tpl, seq_len, pad_id);
            out.push_back({{"input_ids", enc.input_ids}, {"attention_mask", enc.attention_mask}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    if (mode == "--probe-clip" && argc == 5) {
        std::ifstream f(argv[2], std::ios::binary);
        const std::string tok_json((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const auto vocab_sz = std::stoi(argv[3]);
        std::ifstream cf(argv[4]);
        const auto prompts = nlohmann::json::parse(cf);
        ClipBpeTokenizer tok(tok_json, vocab_sz, 77);
        nlohmann::json out = nlohmann::json::array();
        for (const auto& p : prompts) {
            const auto enc = tok.encode(p.get<std::string>());
            out.push_back({{"input_ids", enc.input_ids},
                           {"attention_mask", enc.attention_mask},
                           {"eos_index", enc.eos_index}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    if (mode == "--probe-rng" && argc == 4) {
        std::ifstream cf(argv[2]);
        const int out_fd = std::stoi(argv[3]);
        const auto spec = nlohmann::json::parse(cf);
        TorchCpuGenerator rng(spec.at("seed").get<std::uint32_t>());
        const auto& calls = spec.at("calls");
        if (!calls.is_array() || calls.size() > 64U)
            throw std::invalid_argument("Invalid --probe-rng calls list");
        for (const auto& call : calls) {
            const auto n_i64 = call.at("count").get<std::int64_t>();
            if (n_i64 < 1 || n_i64 > 67108864LL)
                throw std::invalid_argument("--probe-rng count out of range");
            const auto n = static_cast<std::size_t>(n_i64);
            const auto dt = call.at("dtype").get<std::string>();
            std::vector<float> vals(n);
            if (dt == "bf16")
                rng.normal_bf16_as_f32(vals.data(), n);
            else if (dt == "f32")
                rng.normal_f32(vals.data(), n);
            else
                throw std::invalid_argument("Unsupported --probe-rng dtype");
            write_inherited_regular_fd(out_fd, vals.data(), n * sizeof(float));
        }
        return 0;
    }
    if (mode == "--probe-piflow" && argc == 5) {
        std::ifstream sf(argv[2]);
        const int out_fd = std::stoi(argv[4]);
        const auto spec = nlohmann::json::parse(sf);
        const int n_grid_i = spec.at("n_grid").get<int>();
        const int num_steps_i = spec.at("num_steps").get<int>();
        const auto tokens_i64 = spec.at("tokens").get<std::int64_t>();
        const auto channels_i64 = spec.at("channels").get<std::int64_t>();
        if (n_grid_i < 1 || n_grid_i > 32 || num_steps_i < 1 || num_steps_i > 256 ||
            tokens_i64 < 1 || tokens_i64 > 65536LL || channels_i64 < 1 || channels_i64 > 4096LL) {
            throw std::invalid_argument("--probe-piflow dimensions out of bounded range");
        }
        PiflowScheduler sched(spec.at("num_train_timesteps").get<int>(),
                              spec.at("shift").get<float>(), n_grid_i, spec.at("eps").get<float>(),
                              spec.at("final_step_size_scale").get<float>(),
                              spec.at("num_policy_substeps").get<int>());
        const auto schedule = sched.make_schedule(num_steps_i);
        const auto tokens = static_cast<std::size_t>(tokens_i64);
        const auto channels = static_cast<std::size_t>(channels_i64);
        const auto n_grid = static_cast<std::size_t>(n_grid_i);
        const std::size_t sample_elems = tokens * channels;
        const std::size_t vel_elems = sample_elems * n_grid;
        const std::uint64_t expected_total_bytes =
            (static_cast<std::uint64_t>(sample_elems) +
             static_cast<std::uint64_t>(vel_elems) * static_cast<std::uint64_t>(num_steps_i)) *
            sizeof(float);
        if (expected_total_bytes > 64ULL * 1024ULL * 1024ULL)
            throw std::invalid_argument("--probe-piflow exceeds 64 MiB probe byte budget");

        std::ifstream bin_in(argv[3], std::ios::binary | std::ios::ate);
        if (!bin_in || static_cast<std::uint64_t>(bin_in.tellg()) != expected_total_bytes)
            throw std::runtime_error("--probe-piflow binary input size mismatch");
        bin_in.seekg(0, std::ios::beg);
        auto read_exact_floats = [&](std::vector<float>& dst) {
            const auto need = static_cast<std::streamsize>(dst.size() * sizeof(float));
            if (!bin_in.read(reinterpret_cast<char*>(dst.data()), need) || bin_in.gcount() != need)
                throw std::runtime_error("Truncated --probe-piflow binary input");
        };
        std::vector<float> init_f32(sample_elems);
        read_exact_floats(init_f32);
        std::vector<std::uint16_t> sample(sample_elems);
        for (std::size_t i = 0; i < sample_elems; ++i)
            sample[i] = float_to_bf16(init_f32[i]);

        std::vector<float> vel(vel_elems);
        for (int step = 0; step < num_steps_i; ++step) {
            read_exact_floats(vel);
            sched.step_bf16(vel.data(), sample.data(), tokens, channels, schedule, step);
        }
        if (bin_in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Trailing bytes in --probe-piflow binary input");

        std::vector<float> final_f32(sample_elems);
        for (std::size_t i = 0; i < sample_elems; ++i)
            final_f32[i] = bf16_to_float(sample[i]);
        write_inherited_regular_fd(out_fd, final_f32.data(), final_f32.size() * sizeof(float));
        std::cout
            << nlohmann::json{{"timesteps", schedule.timesteps}, {"sigmas", schedule.sigmas}}.dump()
            << '\n';
        return 0;
    }
    if (mode == "--probe-image" && argc == 6) {
        const auto img = read_rgb_image_file(argv[2]);
        const int dst_h = std::stoi(argv[3]);
        const int dst_w = std::stoi(argv[4]);
        const int out_fd = std::stoi(argv[5]);
        if (dst_h < 16 || dst_h > 1024 || dst_w < 16 || dst_w > 1024)
            throw std::invalid_argument("--probe-image destination size out of [16, 1024]");
        trtmc::internal::ImageView view{img.pixels.data(),
                                        img.pixels.size(),
                                        img.height,
                                        img.width,
                                        3,
                                        trtmc::internal::ImageFormat::UInt8};
        const auto nchw = preprocess_reference_image(view, dst_h, dst_w);
        write_inherited_regular_fd(out_fd, nchw.data(), nchw.size() * sizeof(float));
        return 0;
    }
    std::cerr << "Invalid probe invocation\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1)
        return run_probe(argc, argv);
    test_json_and_runtime_config();
    test_rng_bf16_tail_semantics();
    test_piflow_and_image_contracts();
    std::cout << "kandinsky6 host unit tests passed\n";
    return 0;
}
