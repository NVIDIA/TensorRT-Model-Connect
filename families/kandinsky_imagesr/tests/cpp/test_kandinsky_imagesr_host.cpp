/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky_imagesr/runtime/config.h"
#include "families/kandinsky_imagesr/runtime/tiling.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::kandinsky_imagesr;

void check(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(std::string("check failed: ") + msg);
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg, const char* expected_substr = nullptr) {
    bool threw = false;
    std::string what_msg;
    try {
        fn();
    } catch (const std::exception& ex) {
        threw = true;
        what_msg = ex.what();
    }
    if (!threw)
        throw std::runtime_error(std::string("expected exception: ") + msg);
    if (expected_substr != nullptr && what_msg.find(expected_substr) == std::string::npos) {
        throw std::runtime_error(std::string("unexpected diagnostic for ") + msg + ": got '" +
                                 what_msg + "', expected substring '" + expected_substr + "'");
    }
}

std::string replace_once(std::string src, const std::string& from, const std::string& to) {
    const auto pos = src.find(from);
    check(pos != std::string::npos, "replace_once pattern present");
    src.replace(pos, from.size(), to);
    return src;
}

const char* kValidRuntimeJson = R"({
  "tile_size": 1024,
  "latent_size": 128,
  "latent_channels": 16,
  "seq_len": 4096,
  "model_dim": 2560,
  "num_dit_chunks": 5,
  "default_overlap": 0.25,
  "upscale_factors": [1, 2, 4],
  "default_upscale_factor": 4,
  "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
  "baked_timesteps": [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38]
})";

void test_config_parsing() {
    const auto cfg = parse_runtime_config(kValidRuntimeJson);
    check(cfg.tile_size == 1024, "tile_size");
    check(cfg.num_dit_chunks == 5, "num_dit_chunks");
    check(cfg.baked_timesteps.size() == 24, "baked_timesteps size");

    const std::string valid_str(kValidRuntimeJson);
    const std::string dup_json = replace_once(valid_str, "\"tile_size\": 1024,",
                                              "\"tile_size\": 1024, \"tile_size\": 1024,");
    expect_throws([&] { parse_runtime_config(dup_json); }, "duplicate JSON keys",
                  "duplicate JSON key");
    const std::string bool_json =
        replace_once(valid_str, "\"tile_size\": 1024,", "\"tile_size\": true,");
    expect_throws([&] { parse_runtime_config(bool_json); }, "bool as integer",
                  "requires integer key tile_size");
    std::string nul_json = valid_str;
    nul_json.push_back('\0');
    nul_json += "trailing_junk";
    expect_throws([&] { parse_runtime_config(nul_json); }, "raw NUL byte", "NUL byte");
    expect_throws([] { parse_runtime_config("[]"); }, "non-object root", "JSON object");

    // Missing advertised creativity preset must fail at bundle load time.
    const std::string missing_preset_json = replace_once(valid_str, ", 0.38]", "]");
    expect_throws([&] { parse_runtime_config(missing_preset_json); }, "missing creativity preset",
                  "not in the bundle's baked_timesteps");

    // Legacy x1 schedule uses exact equality with 0.025 (matching upstream pipeline.py).
    const std::string legacy_x1_json =
        replace_once(replace_once(valid_str, "\"1\": 0.05", "\"1\": 0.025"), "0.005, 0.015",
                     "0.005, 0.01, 0.015, 0.02");
    const auto legacy_cfg = parse_runtime_config(legacy_x1_json);
    const auto legacy_fields = make_config_fields(legacy_cfg);
    const Span<const internal::ConfigField> legacy_span{legacy_fields.data(), legacy_fields.size()};
    const std::vector<internal::ConfigEntry> x1_c1 = {
        {"upscale_factor", std::int64_t{1}},
        {"creativity", std::int64_t{1}},
    };
    const auto legacy_res = resolve_request_config(
        legacy_cfg, legacy_span, internal::ConfigView{x1_c1.data(), x1_c1.size()});
    check(std::abs(legacy_res.timestep - 0.01) < 1e-12, "legacy x1 exact 0.025 selects 0.01");

    const std::string near_legacy_json = replace_once(valid_str, "\"1\": 0.05", "\"1\": 0.0250005");
    const auto near_cfg = parse_runtime_config(near_legacy_json);
    const auto near_fields = make_config_fields(near_cfg);
    const Span<const internal::ConfigField> near_span{near_fields.data(), near_fields.size()};
    const auto near_res = resolve_request_config(near_cfg, near_span,
                                                 internal::ConfigView{x1_c1.data(), x1_c1.size()});
    check(std::abs(near_res.timestep - 0.015) < 1e-12,
          "non-exact 0.0250005 selects recalibrated x1 table (0.015)");

    const auto fields = make_config_fields(cfg);
    const Span<const internal::ConfigField> fspan{fields.data(), fields.size()};

    // Default request resolves to x4, t=0.244 (index 17), overlap=0.25.
    const auto def = resolve_request_config(cfg, fspan, {});
    check(def.upscale_factor == 4, "default factor");
    check(def.timestep_index == 17, "default timestep index");
    check(std::abs(def.overlap - 0.25) < 1e-12, "default overlap");

    // Creativity preset for x2 level 0 -> 0.07 (index 5).
    const std::vector<internal::ConfigEntry> c_entries = {
        {"upscale_factor", std::int64_t{2}},
        {"creativity", std::int64_t{0}},
        {"overlap", 0.5},
    };
    const auto res = resolve_request_config(
        cfg, fspan, internal::ConfigView{c_entries.data(), c_entries.size()});
    check(res.upscale_factor == 2, "x2 factor");
    check(res.timestep_index == 5, "x2 creativity 0 index");
    check(std::abs(res.overlap - 0.5) < 1e-12, "overlap 0.5");

    // Mutual exclusivity between creativity and one_step_t.
    const std::vector<internal::ConfigEntry> conflict = {
        {"creativity", std::int64_t{4}},
        {"one_step_t", 0.244},
    };
    expect_throws(
        [&] {
            resolve_request_config(cfg, fspan,
                                   internal::ConfigView{conflict.data(), conflict.size()});
        },
        "mutually exclusive creativity and one_step_t");

    // Unbaked timestep rejected.
    const std::vector<internal::ConfigEntry> bad_t = {{"one_step_t", 0.12345}};
    expect_throws(
        [&] {
            resolve_request_config(cfg, fspan, internal::ConfigView{bad_t.data(), bad_t.size()});
        },
        "unbaked timestep");

    // Out-of-range overlap rejected.
    const std::vector<internal::ConfigEntry> bad_ov = {{"overlap", 1.0}};
    expect_throws(
        [&] {
            resolve_request_config(cfg, fspan, internal::ConfigView{bad_ov.data(), bad_ov.size()});
        },
        "overlap >= 1");

    // Out-of-range creativity rejected.
    const std::vector<internal::ConfigEntry> bad_cr = {{"creativity", std::int64_t{9}}};
    expect_throws(
        [&] {
            resolve_request_config(cfg, fspan, internal::ConfigView{bad_cr.data(), bad_cr.size()});
        },
        "creativity > 8");
}

void test_tiling_and_blending() {
    const auto p_single = tile_positions(240, 256, 192);
    check(p_single.size() == 1 && p_single[0] == 0, "single tile when len <= tile");

    const auto p_two = tile_positions(320, 256, 192);
    check(p_two.size() == 2 && p_two[0] == 0 && p_two[1] == 64, "two overlapping tiles");

    const auto p_exact = tile_positions(512, 256, 128);
    check(p_exact.size() == 3 && p_exact[0] == 0 && p_exact[1] == 128 && p_exact[2] == 256,
          "exact tile coverage");

    // Single full-boundary window must be all ones.
    const auto w_all = boundary_aware_window(16, 16, true, true, true, true);
    for (float v : w_all)
        check(std::abs(v - 1.0F) < 1e-6F, "all-boundary window is 1.0");

    // Synthetic unequal-tile blend must match upstream periodic Hann window and 1e-6 floor.
    {
        constexpr double kPi = 3.14159265358979323846;
        constexpr std::int32_t kTile = 16;
        constexpr std::int32_t kOutH = 16;
        constexpr std::int32_t kOutW =
            24; // two horizontal tiles at left=0 and left=8 (8px overlap)
        const std::size_t tile_plane = static_cast<std::size_t>(kTile) * kTile;
        std::vector<float> tile0(3 * tile_plane, 0.2F);
        std::vector<float> tile1(3 * tile_plane, 0.8F);
        std::vector<float> accum(3 * static_cast<std::size_t>(kOutH) * kOutW, 0.0F);
        std::vector<float> weights(static_cast<std::size_t>(kOutH) * kOutW, 0.0F);
        const auto win0 = boundary_aware_window(kTile, kTile, true, true, true, false);
        const auto win1 = boundary_aware_window(kTile, kTile, true, true, false, true);
        accumulate_tile(tile0.data(), win0.data(), kTile, 0, 0, kOutH, kOutW, accum, weights);
        accumulate_tile(tile1.data(), win1.data(), kTile, 0, 8, kOutH, kOutW, accum, weights);
        const auto blended = finalize_blended_image(accum, weights, kOutH, kOutW, kOutH, kOutW);

        for (std::int32_t x = 0; x < kOutW; ++x) {
            double w0 = 0.0;
            if (x < kTile) {
                w0 = (x < kTile / 2)
                         ? 1.0
                         : (0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(x) / kTile));
            }
            double w1 = 0.0;
            if (x >= 8) {
                const std::int32_t lx = x - 8;
                w1 = (lx >= kTile / 2)
                         ? 1.0
                         : (0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(lx) / kTile));
            }
            const double expected = (0.2 * w0 + 0.8 * w1) / std::max(w0 + w1, 1e-6);
            const float actual = blended.pixels[static_cast<std::size_t>(x) * 3];
            check(std::abs(actual - static_cast<float>(expected)) < 1e-5F,
                  "unequal-tile blend matches upstream periodic Hann formula");
        }
    }

    auto run_constant_blend = [](std::uint32_t h, std::uint32_t w, std::int32_t lq_tile,
                                 std::int32_t factor, double overlap) {
        std::vector<float> rgb(static_cast<std::size_t>(h) * w * 3);
        for (std::size_t i = 0; i < static_cast<std::size_t>(h) * w; ++i) {
            rgb[3 * i + 0] = 0.25F;
            rgb[3 * i + 1] = 0.50F;
            rgb[3 * i + 2] = 0.75F;
        }
        const internal::ImageView view{rgb.data(), rgb.size() * sizeof(float),    h, w,
                                       3,          internal::ImageFormat::Float32};
        const auto plan = plan_tiling(view, lq_tile, factor, overlap);
        const auto padded = validate_and_pad_input(view, lq_tile);
        const std::int32_t tile_hr = lq_tile * factor;
        std::vector<float> accum(static_cast<std::size_t>(3) *
                                     static_cast<std::size_t>(plan.out_h) *
                                     static_cast<std::size_t>(plan.out_w),
                                 0.0F);
        std::vector<float> weights(
            static_cast<std::size_t>(plan.out_h) * static_cast<std::size_t>(plan.out_w), 0.0F);
        for (std::size_t r = 0; r < plan.tops.size(); ++r) {
            const std::int32_t top_hr = plan.tops[r] * factor;
            const bool is_top = (r == 0) || (plan.tops[r - 1] * factor + tile_hr <= top_hr);
            const bool is_bottom =
                (r + 1 == plan.tops.size()) || (top_hr + tile_hr <= plan.tops[r + 1] * factor);
            for (std::size_t c = 0; c < plan.lefts.size(); ++c) {
                const std::int32_t left_hr = plan.lefts[c] * factor;
                const bool is_left = (c == 0) || (plan.lefts[c - 1] * factor + tile_hr <= left_hr);
                const bool is_right = (c + 1 == plan.lefts.size()) ||
                                      (left_hr + tile_hr <= plan.lefts[c + 1] * factor);
                const auto tile =
                    extract_and_upscale_tile(padded, plan.tops[r], plan.lefts[c], lq_tile, tile_hr);
                const auto win =
                    boundary_aware_window(tile_hr, tile_hr, is_top, is_bottom, is_left, is_right);
                accumulate_tile(tile.data(), win.data(), tile_hr, top_hr, left_hr, plan.out_h,
                                plan.out_w, accum, weights);
            }
        }
        const auto result = finalize_blended_image(accum, weights, plan.out_h, plan.out_w,
                                                   plan.orig_h * factor, plan.orig_w * factor);
        check(result.height == static_cast<std::int32_t>(h * factor), "cropped height");
        check(result.width == static_cast<std::int32_t>(w * factor), "cropped width");
        for (std::size_t i = 0; i < static_cast<std::size_t>(result.height) * result.width; ++i) {
            check(std::abs(result.pixels[3 * i + 0] - 0.25F) < 1e-5F, "constant R");
            check(std::abs(result.pixels[3 * i + 1] - 0.50F) < 1e-5F, "constant G");
            check(std::abs(result.pixels[3 * i + 2] - 0.75F) < 1e-5F, "constant B");
        }
    };

    // Standard overlapping tiles with vertical replicate padding.
    run_constant_blend(24, 36, 32, 2, 0.5);
    // Zero-overlap abutting tiles must not produce black seam lines.
    run_constant_blend(32, 64, 32, 2, 0.0);
    // Small overlap in both axes preserves constant images across interior and corners.
    run_constant_blend(63, 63, 32, 1, 1.0 / 32.0);

    // Exact inclusive limit: 2048x2048 at x4 produces 8192x8192 = 64 Mi pixels (allowed).
    std::uint8_t dummy_byte = 0;
    const internal::ImageView exact_limit{&dummy_byte, static_cast<std::size_t>(2048) * 2048 * 3,
                                          2048,        2048,
                                          3,           internal::ImageFormat::UInt8};
    const auto limit_plan = plan_tiling(exact_limit, 256, 4, 0.25);
    check(limit_plan.out_h == 8192 && limit_plan.out_w == 8192, "inclusive 64 Mi limit allowed");

    // Reject oversized output (4096x4096 at x4 -> 16384x16384 = 256 Mi > 64 Mi) and excess tiles.
    const internal::ImageView huge_out{&dummy_byte, static_cast<std::size_t>(4096) * 4096 * 3,
                                       4096,        4096,
                                       3,           internal::ImageFormat::UInt8};
    expect_throws([&] { plan_tiling(huge_out, 256, 4, 0.25); }, "output exceeds kMaxOutputPixels",
                  "output resolution exceeds");
    const internal::ImageView many_tiles{&dummy_byte, static_cast<std::size_t>(1024) * 1024 * 3,
                                         1024,        1024,
                                         3,           internal::ImageFormat::UInt8};
    expect_throws([&] { plan_tiling(many_tiles, 256, 4, 0.999); }, "tile count exceeds limit",
                  "tile count exceeds");

    // Reject non-finite float input.
    std::vector<float> bad_rgb(24 * 36 * 3, 0.5F);
    bad_rgb[0] = std::numeric_limits<float>::quiet_NaN();
    const internal::ImageView bad_view{
        bad_rgb.data(), bad_rgb.size() * sizeof(float), 24, 36, 3, internal::ImageFormat::Float32};
    expect_throws([&] { validate_and_pad_input(bad_view, 32); }, "NaN input pixel");
}

void test_provenance_validation() {
    const auto cfg = parse_runtime_config(kValidRuntimeJson);
    const char* valid_prov = R"({
      "version": 1,
      "producer": {"name": "tensorrt-model-connect", "version": "0.1.0"},
      "build": {"precision": "bf16", "image_height": null, "image_width": null}
    })";
    validate_provenance_json(valid_prov, cfg);

    const char* matching_dims = R"({
      "version": 1,
      "producer": {"name": "tensorrt-model-connect"},
      "build": {"precision": "bf16", "image_height": 1024, "image_width": 1024}
    })";
    validate_provenance_json(matching_dims, cfg);

    expect_throws(
        [&] {
            validate_provenance_json(
                R"({"version": 2, "producer": {"name": "tensorrt-model-connect"}, "build": {"precision": "bf16"}})",
                cfg);
        },
        "unsupported provenance version");
    expect_throws(
        [&] {
            validate_provenance_json(
                R"({"version": 1, "producer": {"name": "other"}, "build": {"precision": "bf16"}})",
                cfg);
        },
        "wrong producer name", "producer.name");
    expect_throws(
        [&] {
            validate_provenance_json(
                R"({"version": 1, "producer": {"name": "tensorrt-model-connect"}, "build": {"precision": "fp16"}})",
                cfg);
        },
        "wrong precision", "build.precision");
    expect_throws(
        [&] {
            validate_provenance_json(
                R"({"version": 1, "producer": {"name": "tensorrt-model-connect"}, "build": {"precision": "bf16", "image_height": 512}})",
                cfg);
        },
        "mismatched image_height", "image_height");
}

} // namespace

int main() {
    try {
        test_config_parsing();
        test_provenance_validation();
        test_tiling_and_blending();
        std::cout << "test_kandinsky_imagesr_host: ALL PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "test_kandinsky_imagesr_host FAILED: " << ex.what() << "\n";
        return 1;
    }
}
