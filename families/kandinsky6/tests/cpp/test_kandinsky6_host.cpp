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
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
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

    // Per-axis check isolated from common spatial_multiple 24:
    // - for [1, 3, 2], width=888 (`888 % 24 == 0`, `latent_width=111`) fails `width % 16 == 0`!
    auto per_axis_w = nonsq_ok;
    per_axis_w["width"] = 888;
    per_axis_w["latent_width"] = 111;
    expect_throws([&] { parse_runtime_config(per_axis_w.dump()); },
                  "width 888 passing multiple-of-24 must fail per-axis multiple-of-16");
    // - for [1, 2, 3], height=456 (`456 % 24 == 0`, `latent_height=57`) fails `height % 16 == 0`!
    auto per_axis_h = nonsq_ok;
    per_axis_h["transformer"]["patch_size"] = {1, 2, 3};
    per_axis_h["height"] = 456;
    per_axis_h["latent_height"] = 57;
    per_axis_h["width"] = 480;
    per_axis_h["latent_width"] = 60;
    expect_throws([&] { parse_runtime_config(per_axis_h.dump()); },
                  "height 456 passing multiple-of-24 must fail per-axis multiple-of-16");

    // Lower PiFlow shift bound (0.5F) matches Diffusers 0.42.1 exactly, while < 0.5F is rejected!
    expect_throws([] { PiflowScheduler(1000, 0.25F, 10, 1.0e-6F, 0.5F, 128); },
                  "Out-of-range PiFlow shift < 0.5 must fail");
    expect_throws([] { PiflowScheduler(1000, 5.0F, 10, 1.0e-6F, 0.5F, 4097); },
                  "Out-of-range PiFlow num_policy_substeps > 4096 must fail");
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

    // Step 9 of default 10-step schedule: exact FP32 division `(x_t - x_0) / denom_sigma` produces
    // Diffusers 0.42.1 BF16 `0xb9e7` (whereas pre-rounded reciprocal multiplication gives
    // `0xb9e6`)!
    std::vector<std::uint16_t> div_sample{0U};
    const std::vector<float> div_vel = {2.265625F, 1.453125F, -3.625F, -2.59375F, -0.625F,
                                        1.953125F, -0.03125F, -3.875F, 2.40625F,  -0.328125F};
    sched.step_bf16(div_vel.data(), div_sample.data(), 1, 1, s, 9);
    check(div_sample[0] == 0xB9E7U,
          "PiFlow step 9 velocity division matches Diffusers 0.42.1 BF16 bits 0xb9e7");

    // Near-tie FP32 substep product (`eps=0.3F`, `num_policy_substeps=5` -> `float32(1-0.3) * 5 ==
    // 3.5F -> 4` substeps via ties-to-even, matching Diffusers 0.42.1 vs FP64 `3.49999994 -> 3`)!
    PiflowScheduler tie35_sched(1000, 2.0F, 4, 0.3F, 1.0F, 5);
    PiflowScheduler ref4_sched(1000, 2.0F, 4, 0.3F, 1.0F, 6); // 0.7 * 6 = 4.2 -> 4 substeps
    PiflowScheduler ref3_sched(1000, 2.0F, 4, 0.3F, 1.0F, 4); // 0.7 * 4 = 2.8 -> 3 substeps
    const auto ts35 = tie35_sched.make_schedule(1);
    std::uint16_t s35 = float_to_bf16(0.5F), s35_tz = s35, s4 = s35, s3 = s35;
    const std::vector<float> v35 = {0.2F, -0.5F, 1.1F, -1.9F};
    std::fesetround(FE_TONEAREST);
    tie35_sched.step_bf16(v35.data(), &s35, 1, 1, ts35, 0);
    ref4_sched.step_bf16(v35.data(), &s4, 1, 1, ts35, 0);
    ref3_sched.step_bf16(v35.data(), &s3, 1, 1, ts35, 0);
    std::fesetround(FE_TOWARDZERO);
    tie35_sched.step_bf16(v35.data(), &s35_tz, 1, 1, ts35, 0);
    std::fesetround(orig_rm);
    check(s35 == s35_tz && s35 == s4 && s35 != s3,
          "FP32 substep product rounds eps=0.3 * 5 = 3.5F to 4 substeps under both FPU modes");

    // PiFlow interval geometry (`segment_arg`, `policy_raw_dst`, `policy_seg`) must ALSO run under
    // `FE_TONEAREST`: 1-step schedule with `shift=2`, `eps=0.2`, `substeps=5`, `sample=0.5`, and
    // `vel={2.40625, -0.90625, -2.21875, 2.84375}` yields BF16 `0x3f33` under both caller modes!
    PiflowScheduler intv_sched(1000, 2.0F, 4, 0.2F, 1.0F, 5);
    const auto intv_s = intv_sched.make_schedule(1);
    std::uint16_t iv_near = float_to_bf16(0.5F), iv_tz = iv_near;
    const std::vector<float> iv_vel = {2.40625F, -0.90625F, -2.21875F, 2.84375F};
    std::fesetround(FE_TONEAREST);
    intv_sched.step_bf16(iv_vel.data(), &iv_near, 1, 1, intv_s, 0);
    std::fesetround(FE_TOWARDZERO);
    intv_sched.step_bf16(iv_vel.data(), &iv_tz, 1, 1, intv_s, 0);
    std::fesetround(orig_rm);
    check(iv_near == 0x3F33U && iv_tz == 0x3F33U,
          "PiFlow interval + rollout matches BF16 0x3f33 independent of caller rounding mode");

    // `make_schedule` must also run under `FE_TONEAREST` so caller rounding mode never changes
    // `raw_timesteps` or `sigmas`, AND zero-weight unused `x0_grid` overflow (`0 * Inf`) must not
    // turn a finite 1-substep rollout into NaN!
    std::fesetround(FE_TONEAREST);
    const auto sched_near = sched.make_schedule(10);
    std::fesetround(FE_TOWARDZERO);
    const auto sched_tz = sched.make_schedule(10);
    std::fesetround(orig_rm);
    check(sched_near.raw_timesteps == sched_tz.raw_timesteps &&
              sched_near.sigmas == sched_tz.sigmas && sched_near.timesteps == sched_tz.timesteps,
          "make_schedule is invariant under caller FPU rounding mode");

    PiflowScheduler zero_wt_sched(1000, 1.0F, 2, 1.0e-6F, 1.0F, 1);
    const auto zw_s = zero_wt_sched.make_schedule(1);
    const std::uint16_t orig_zw = float_to_bf16(-3.0e38F);
    std::uint16_t zw_samp = orig_zw, zw_ctrl = orig_zw;
    // At s=0 (1 substep), rel=1 -> w0=0.0, w1=1.0: unused v[0]=+3e38 would overflow
    // `x_src - sigma * v[0]` to -Inf while active v[1]=-1e38 moves the sample to a non-zero finite
    // value matching the non-overflowing control `{0.0F, -1.0e38F}` bit-for-bit!
    const std::vector<float> zw_vel = {3.0e38F, -1.0e38F};
    const std::vector<float> zw_ctrl_vel = {0.0F, -1.0e38F};
    zero_wt_sched.step_bf16(zw_vel.data(), &zw_samp, 1, 1, zw_s, 0);
    zero_wt_sched.step_bf16(zw_ctrl_vel.data(), &zw_ctrl, 1, 1, zw_s, 0);
    check(std::isfinite(bf16_to_float(zw_samp)) && zw_samp == zw_ctrl && zw_ctrl != orig_zw &&
              bf16_to_float(zw_ctrl) != 0.0F,
          "Zero-weight unused grid point overflow matches non-overflowing nonzero rollout bits");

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

    // Truncated PiflowSchedule vector must be rejected before indexing on otherwise valid inputs!
    std::vector<std::uint16_t> ok_samp{float_to_bf16(0.25F), float_to_bf16(-0.25F)};
    const std::vector<float> ok_vel{0.0F, 0.0F, 0.0F, 0.0F};
    one_sub_sched.step_bf16(ok_vel.data(), ok_samp.data(), 1, 2, os, 0);
    auto bad_sched = os;
    bad_sched.sigmas.pop_back();
    bool got_malformed_sched = false;
    try {
        one_sub_sched.step_bf16(ok_vel.data(), ok_samp.data(), 1, 2, bad_sched, 0);
    } catch (const std::invalid_argument& ex) {
        got_malformed_sched =
            std::string_view(ex.what()).find("Malformed PiflowSchedule") != std::string_view::npos;
    }
    check(got_malformed_sched,
          "Truncated schedule sigmas vector must throw Malformed PiflowSchedule");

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

    // Float32 nearest-neighbor resize width 20 -> 864 at output column 648 must match PyTorch 2.12
    // FP32 `floor(648 * float32(20) / float32(864)) == 14` (not integer `648 * 20 / 864 == 15`)!
    std::vector<float> nn_src(16 * 20 * 3, 0.0F);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 20; ++x) {
            const float v = static_cast<float>(x) / 20.0F;
            for (int c = 0; c < 3; ++c)
                nn_src[(y * 20 + x) * 3 + c] = v;
        }
    }
    trtmc::internal::ImageView nn_view{nn_src.data(),
                                       nn_src.size() * sizeof(float),
                                       16,
                                       20,
                                       3,
                                       trtmc::internal::ImageFormat::Float32};
    const auto nn_out = preprocess_reference_image(nn_view, 16, 864);
    check(std::fabs(nn_out[648] - (2.0F * (14.0F / 20.0F) - 1.0F)) < 1e-6F,
          "Float32 nearest-neighbor 20->864 column 648 selects source column 14");

    // Pillow 13 `UInt8` pass-order parity on `640 x 1600 -> 512 x 512` (full resize `512 x 1280`
    // has `dh_removed = 320 > 2 * dw_removed = 256`, selecting vertical pass first)!
    std::vector<std::uint8_t> tall_u8(1600U * 640U * 3U, 0);
    for (std::size_t y = 0; y < 1600U; ++y) {
        for (std::size_t x = 0; x < 640U; ++x) {
            const auto v = static_cast<std::uint8_t>(((x * 73U) ^ (y * 151U)) & 0xFFU);
            const std::size_t p = (y * 640U + x) * 3U;
            tall_u8[p + 0] = v;
            tall_u8[p + 1] = static_cast<std::uint8_t>(255U - v);
            tall_u8[p + 2] = static_cast<std::uint8_t>((v * 3U) & 0xFFU);
        }
    }
    trtmc::internal::ImageView tall_view{
        tall_u8.data(), tall_u8.size(), 1600, 640, 3, trtmc::internal::ImageFormat::UInt8};
    const auto tall_out = preprocess_reference_image(tall_view, 512, 512);
    // Verified against Pillow 13.0.0 `Image.resize((512, 1280), LANCZOS).crop((0, 384, 512, 896))`:
    // at (y=116, x=294, c=2), Pillow's V-then-H pass gives byte 9, whereas H-then-V gives 39!
    const float exp_tall_px = 2.0F * (9.0F / 255.0F) - 1.0F;
    check(tall_out.size() == 3U * 512U * 512U &&
              std::fabs(tall_out[2U * 512U * 512U + 116U * 512U + 294U] - exp_tall_px) < 1e-6F,
          "640x1600 -> 512x512 Lanczos matches Pillow 13 V-then-H byte 9 (vs H-then-V 39)");

    // 1. File-type rejection on character device (`/dev/null`) and directory (`.`):
    for (const char* non_reg : {"/dev/null", "."}) {
        bool rejected_non_regular = false;
        try {
            (void)read_rgb_image_file(non_reg);
        } catch (const std::invalid_argument& ex) {
            rejected_non_regular =
                std::string_view(ex.what()).find("not a regular file") != std::string_view::npos;
        }
        check(rejected_non_regular,
              "Non-regular path must be rejected nonblocking with not-a-regular-file diagnostic");
    }

#ifdef TRTMC_KANDINSKY6_TEST_WORK_DIR
    // 2. Separate nonblocking named-pipe test rooted in the configured CMake build directory
    // (`TRTMC_KANDINSKY6_TEST_WORK_DIR`), letting cleanup run before `check()` reports failure!
    {
        std::string dir_tpl = std::string(TRTMC_KANDINSKY6_TEST_WORK_DIR) + "/k6_fifo_XXXXXX";
        char* created_dir = ::mkdtemp(dir_tpl.data());
        check(created_dir != nullptr, "mkdtemp in CMake build dir succeeded");
        bool child_exited = false;
        int wstatus = 0;
        {
            const std::string fifo_dir(created_dir);
            const std::string fifo_path = fifo_dir + "/writerless.png";
            struct WorkDirFifoCleanup {
                std::string fifo;
                std::string dir;
                ~WorkDirFifoCleanup() noexcept {
                    (void)::unlink(fifo.c_str());
                    (void)::rmdir(dir.c_str());
                }
            } cleanup_fifo{fifo_path, fifo_dir};
            if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
                const pid_t child = ::fork();
                if (child == 0) {
                    try {
                        (void)read_rgb_image_file(fifo_path);
                    } catch (const std::invalid_argument& ex) {
                        if (std::string_view(ex.what()).find("not a regular file") !=
                            std::string_view::npos) {
                            _exit(0);
                        }
                        _exit(3);
                    } catch (...) {
                        _exit(4);
                    }
                    _exit(2);
                } else if (child > 0) {
                    for (int poll_i = 0; poll_i < 150; ++poll_i) {
                        const pid_t wr = ::waitpid(child, &wstatus, WNOHANG);
                        if (wr == child) {
                            child_exited = true;
                            break;
                        }
                        const timespec req_ts{0, 10'000'000L}; // 10 ms
                        (void)::nanosleep(&req_ts, nullptr);
                    }
                    if (!child_exited) {
                        (void)::kill(child, SIGKILL);
                        (void)::waitpid(child, &wstatus, 0);
                    }
                }
            }
        }
        check(child_exited, "read_rgb_image_file blocked on writerless FIFO (O_NONBLOCK missing)");
        check(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
              "Child rejected writerless FIFO nonblocking with not-a-regular-file diagnostic");
    }
#endif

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
        const float val = -0.5F + 0.025F * static_cast<float>(f); // [-0.5, -0.1], frame 0 -> 0.25F!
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
    // Frame 0 preserves tile0[0] (-0.5F -> 0.5*(-0.5) + 0.5 = 0.25F, strictly non-zero)!
    check(std::fabs(assembled[0] - 0.25F) < 1e-6F,
          "Frame 0 preserves non-zero first frame of tile 0");
    // Frame 13 blends tile0[13] (-0.175F, weight 1.0) with tile1[1] (0.15F, weight 0.0) — NOT
    // sentinel 0.99F!
    check(std::fabs(assembled[13 * 12] - (0.5F * (-0.175F) + 0.5F)) < 1e-6F,
          "Tile 1 drops frame 0 sentinel before temporal blend at frame 13");
    // Frame 14 blends tile0[14] (-0.15F, weight 0.75) with tile1[2] (0.20F, weight 0.25)
    const float exp_f14 = 0.5F * (0.75F * (-0.15F) + 0.25F * 0.20F) + 0.5F;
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

std::string read_regular_file_bytes(const char* path, std::size_t max_bytes = 64U * 1024U * 1024U) {
    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path, flags);
    if (fd < 0)
        throw std::runtime_error(std::string("Failed opening regular probe file: ") + path);
    struct FdGuard {
        int fd;
        ~FdGuard() noexcept {
            if (fd >= 0)
                (void)::close(fd);
        }
    } guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<std::uint64_t>(st.st_size) > max_bytes) {
        throw std::invalid_argument(std::string("Non-regular or oversized probe file: ") + path);
    }
    std::string out(static_cast<std::size_t>(st.st_size), '\0');
    std::size_t done = 0;
    while (done < out.size()) {
        const ssize_t n = ::read(fd, out.data() + done, out.size() - done);
        if (n <= 0)
            throw std::runtime_error(std::string("Failed reading probe file: ") + path);
        done += static_cast<std::size_t>(n);
    }
    char extra = 0;
    if (::read(fd, &extra, 1) != 0)
        throw std::runtime_error(std::string("Probe file grew during read: ") + path);
    return out;
}

int parse_strict_i32_arg(const char* raw, int lo, int hi) {
    const std::string s(raw);
    std::size_t idx = 0;
    const long long v = std::stoll(s, &idx, 10);
    if (idx != s.size() || v < lo || v > hi)
        throw std::invalid_argument("Invalid integer probe argument: " + s);
    return static_cast<int>(v);
}

std::string probe_str(const nlohmann::json& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_string())
        throw std::invalid_argument(std::string("Missing string probe field: ") + key);
    return obj.at(key).get<std::string>();
}

std::int64_t probe_i64(const nlohmann::json& obj, const char* key, std::int64_t lo,
                       std::int64_t hi) {
    if (!obj.contains(key) || obj.at(key).is_boolean() || !obj.at(key).is_number_integer())
        throw std::invalid_argument(std::string("Missing integer probe field: ") + key);
    const auto v = obj.at(key).get<std::int64_t>();
    if (v < lo || v > hi)
        throw std::invalid_argument(std::string("Out-of-range integer probe field: ") + key);
    return v;
}

int run_probe(int argc, char** argv) {
    const std::string mode(argv[1]);
    if (mode == "--probe-qwen" && argc == 5) {
        const std::string tok_json = read_regular_file_bytes(argv[2]);
        const int vocab_lim = parse_strict_i32_arg(argv[3], 256, 2000000);
        const auto req = parse_strict_json(read_regular_file_bytes(argv[4]), "probe_qwen_req");
        QwenBpeTokenizer tok(tok_json, vocab_lim);
        const auto tpl = probe_str(req, "template");
        const auto seq_len = require_i32(req, "full_seq_len", 1, 4096);
        const auto pad_id = require_i32(req, "pad_id", 0, vocab_lim - 1);
        if (!req.contains("prompts") || !req.at("prompts").is_array() ||
            req.at("prompts").size() > 256U ||
            req.at("prompts").size() * static_cast<std::size_t>(seq_len) > 65536U) {
            throw std::invalid_argument("Qwen probe prompts must be a bounded array");
        }
        nlohmann::json out = nlohmann::json::array();
        for (const auto& p : req.at("prompts")) {
            if (!p.is_string())
                throw std::invalid_argument("Qwen probe prompt must be string");
            const auto enc = tok.encode_templated(p.get<std::string>(), tpl, seq_len, pad_id);
            out.push_back(nlohmann::json{{"input_ids", enc.input_ids},
                                         {"attention_mask", enc.attention_mask}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    if (mode == "--probe-clip" && argc == 5) {
        const std::string tok_json = read_regular_file_bytes(argv[2]);
        const int vocab_sz = parse_strict_i32_arg(argv[3], 258, 2000000);
        const auto prompts = parse_strict_json(read_regular_file_bytes(argv[4]), "probe_clip_req");
        if (!prompts.is_array() || prompts.size() > 256U)
            throw std::invalid_argument("CLIP probe prompts must be a bounded array (<= 256)");
        ClipBpeTokenizer tok(tok_json, vocab_sz, 77);
        nlohmann::json out = nlohmann::json::array();
        for (const auto& p : prompts) {
            if (!p.is_string())
                throw std::invalid_argument("CLIP probe prompt must be string");
            const auto enc = tok.encode(p.get<std::string>());
            out.push_back(nlohmann::json{{"input_ids", enc.input_ids},
                                         {"attention_mask", enc.attention_mask},
                                         {"eos_index", enc.eos_index}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    if (mode == "--probe-rng" && argc == 4) {
        const int out_fd = parse_strict_i32_arg(argv[3], 3, 1048576);
        const auto spec = parse_strict_json(read_regular_file_bytes(argv[2]), "probe_rng_spec");
        const auto seed_i64 = probe_i64(spec, "seed", 0, 4294967295LL);
        TorchCpuGenerator rng(static_cast<std::uint32_t>(seed_i64));
        const auto& calls = spec.at("calls");
        if (!calls.is_array() || calls.size() > 64U)
            throw std::invalid_argument("Invalid --probe-rng calls list");
        std::uint64_t total_rng_samples = 0;
        for (const auto& call : calls) {
            const auto n_i64 = probe_i64(call, "count", 1, 67108864LL);
            total_rng_samples += static_cast<std::uint64_t>(n_i64);
            if (total_rng_samples > 67108864ULL)
                throw std::invalid_argument("--probe-rng aggregate count exceeds 64M samples");
        }
        for (const auto& call : calls) {
            const auto n_i64 = probe_i64(call, "count", 1, 67108864LL);
            const auto n = static_cast<std::size_t>(n_i64);
            const auto dt = probe_str(call, "dtype");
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
        const int out_fd = parse_strict_i32_arg(argv[4], 3, 1048576);
        const auto spec = parse_strict_json(read_regular_file_bytes(argv[2]), "probe_piflow_spec");
        const int n_grid_i = require_i32(spec, "n_grid", 2, 32);
        const int num_steps_i = require_i32(spec, "num_steps", 1, 256);
        const auto tokens_i64 = probe_i64(spec, "tokens", 1, 65536LL);
        const auto channels_i64 = probe_i64(spec, "channels", 1, 4096LL);
        PiflowScheduler sched(
            require_i32(spec, "num_train_timesteps", 1, 100000),
            static_cast<float>(require_finite_f64(spec, "shift", true)), n_grid_i,
            static_cast<float>(require_finite_f64(spec, "eps", true)),
            static_cast<float>(require_finite_f64(spec, "final_step_size_scale", true)),
            require_i32(spec, "num_policy_substeps", 1, 4096));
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

        const std::string bin_raw = read_regular_file_bytes(argv[3]);
        if (bin_raw.size() != expected_total_bytes)
            throw std::runtime_error("--probe-piflow binary input size mismatch");
        std::size_t offset = 0;
        auto read_exact_floats = [&](std::vector<float>& dst) {
            const std::size_t need = dst.size() * sizeof(float);
            if (offset + need > bin_raw.size())
                throw std::runtime_error("Truncated --probe-piflow binary input");
            std::memcpy(dst.data(), bin_raw.data() + offset, need);
            offset += need;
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
        if (offset != bin_raw.size())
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
        const int dst_h = parse_strict_i32_arg(argv[3], 16, 1024);
        const int dst_w = parse_strict_i32_arg(argv[4], 16, 1024);
        const int out_fd = parse_strict_i32_arg(argv[5], 3, 1048576);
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
