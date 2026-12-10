/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/image_preprocess.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
using trtmc::neomme::PreprocessConfig;

void require_true(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(msg);
}

int run_probe(int argc, char** argv) {
    if (argc != 6)
        throw std::invalid_argument("Usage: --probe RGB_F32 HEIGHT WIDTH MAX_SIDE");
    const std::int32_t h = std::stoi(argv[3]);
    const std::int32_t w = std::stoi(argv[4]);
    const std::int32_t max_side = std::stoi(argv[5]);
    if (h <= 0 || w <= 0 ||
        static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(w) > 64ULL * 1024ULL * 1024ULL) {
        throw std::invalid_argument("probe image dimensions out of range");
    }

    const std::size_t count = static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 3U;
    std::vector<float> pixels(count);
    std::ifstream in(argv[2], std::ios::binary);
    in.read(reinterpret_cast<char*>(pixels.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("probe RGB float32 size mismatch");

    PreprocessConfig cfg;
    if (max_side > 0)
        cfg.max_side = max_side;

    const auto res = trtmc::neomme::preprocess_neomme_image(pixels.data(), h, w, cfg, 4096, 4096);
    json meta{{"grid_height", res.grid_height},
              {"grid_width", res.grid_width},
              {"resized_height", res.resized_height},
              {"resized_width", res.resized_width}};
    const std::string header = meta.dump() + "\n";
    if (std::fwrite(header.data(), 1, header.size(), stdout) != header.size() ||
        std::fwrite(res.patches.data(), sizeof(float), res.patches.size(), stdout) !=
            res.patches.size() ||
        std::fflush(stdout) != 0) {
        throw std::runtime_error("failed to write probe patches to stdout");
    }
    return 0;
}

void run_unit_tests() {
    PreprocessConfig cfg;
    trtmc::neomme::validate_preprocess_config(cfg);

    // 1. Non-divisible 50x70 image -> 2x3 patches of 32x32, padded pixels normalize to -1.0f.
    std::vector<float> img(50U * 70U * 3U, 1.0F);
    const auto out = trtmc::neomme::preprocess_neomme_image(img.data(), 50, 70, cfg, 64, 64);
    require_true(out.grid_height == 2 && out.grid_width == 3, "expected 2x3 patch grid");
    require_true(out.resized_height == 50 && out.resized_width == 70, "unexpected resize");
    require_true(out.patches.size() == 6U * 3072U, "patch count mismatch");
    // Top-left pixel of patch (0, 0) was 1.0 -> u8 255 -> (255 - 127.5) / 127.5 = +1.0f.
    require_true(std::abs(out.patches[0] - 1.0F) == 0.0F, "in-bounds white pixel must be +1.0f");
    // Bottom-right pixel of patch (1, 2) (y=63 >= 50, x=95 >= 70) is zero-padded -> -1.0f.
    require_true(std::abs(out.patches.back() - (-1.0F)) == 0.0F,
                 "zero-padded pixel must normalize to -1.0f");

    // 2. Normalized patch footprints stay clamped in [0, 1].
    const auto fp_edge = trtmc::neomme::compute_patch_footprint(1, 2, 32, 50, 70);
    require_true(fp_edge.x_min >= 0.0F && fp_edge.x_max == 1.0F && fp_edge.y_max == 1.0F &&
                     fp_edge.x_min < fp_edge.x_max && fp_edge.y_min < fp_edge.y_max,
                 "boundary patch footprint must clamp at 1.0");

    // 3. Resize budget tests (max_side, float64 tie order, and standalone min_pixels/max_pixels).
    PreprocessConfig side_cfg = cfg;
    side_cfg.max_side = 128;
    const auto [rh, rw] = trtmc::neomme::get_resize_output_size(300, 150, side_cfg);
    require_true(rh == 128 && rw == 64, "max_side proportional resize mismatch");

    // 171 * (193.0 / 342.0) == 96.50000000000001 -> 97 even under FE_DOWNWARD caller mode.
    PreprocessConfig tie_cfg = cfg;
    tie_cfg.max_side = 193;
    const int prev_round = std::fegetround();
    (void)std::fesetround(FE_DOWNWARD);
    const auto [th, tw] = trtmc::neomme::get_resize_output_size(171, 342, tie_cfg);
    (void)std::fesetround(prev_round);
    require_true(th == 97 && tw == 193, "max_side 171x342@193 float64 tie rounding mismatch");

    // Paired min_pixels/max_pixels upscale (max_side unset): 10x20 (200 px) -> 20x40 (800 px).
    PreprocessConfig min_area_cfg = cfg;
    min_area_cfg.min_pixels = 800;
    min_area_cfg.max_pixels = 100000;
    trtmc::neomme::validate_preprocess_config(min_area_cfg);
    std::vector<float> tiny_img(10U * 20U * 3U, 0.5F);
    const auto up_prep =
        trtmc::neomme::preprocess_neomme_image(tiny_img.data(), 10, 20, min_area_cfg, 64, 64);
    require_true(up_prep.resized_height == 20 && up_prep.resized_width == 40,
                 "min_pixels paired upscale mismatch");

    // Paired min_pixels/max_pixels downscale (max_side unset): 100x200 (20000 px) -> 50x100 (5000
    // px).
    PreprocessConfig max_area_cfg = cfg;
    max_area_cfg.min_pixels = 100;
    max_area_cfg.max_pixels = 5000;
    trtmc::neomme::validate_preprocess_config(max_area_cfg);
    std::vector<float> med_img(100U * 200U * 3U, 0.5F);
    const auto dn_prep =
        trtmc::neomme::preprocess_neomme_image(med_img.data(), 100, 200, max_area_cfg, 64, 64);
    require_true(dn_prep.resized_height == 50 && dn_prep.resized_width == 100,
                 "max_pixels paired downscale mismatch");
    std::vector<float> big(300U * 150U * 3U);
    for (std::size_t idx = 0; idx < big.size(); ++idx)
        big[idx] = static_cast<float>((idx * 37U + 13U) % 256U) / 255.0F;
    const auto resized =
        trtmc::neomme::preprocess_neomme_image(big.data(), 300, 150, side_cfg, 64, 64);
    require_true(resized.grid_height == 4 && resized.grid_width == 2, "resized grid mismatch");
    float min_p = resized.patches[0];
    float max_p = resized.patches[0];
    for (float v : resized.patches) {
        require_true(std::isfinite(v) && v >= -1.0F && v <= 1.0F, "resized patch out of [-1, 1]");
        min_p = std::min(min_p, v);
        max_p = std::max(max_p, v);
    }
    require_true(max_p - min_p > 0.25F, "non-uniform gradient collapsed during resize");

    // 4. Reject NaN, Inf, negative, >1.0 pixels, and invalid configs.
    auto bad_nan = img;
    bad_nan[10] = std::numeric_limits<float>::quiet_NaN();
    require_throws(
        [&] { (void)trtmc::neomme::preprocess_neomme_image(bad_nan.data(), 50, 70, cfg, 64, 64); },
        "NaN pixel must be rejected");

    auto bad_range = img;
    bad_range[0] = 1.1F;
    require_throws(
        [&] {
            (void)trtmc::neomme::preprocess_neomme_image(bad_range.data(), 50, 70, cfg, 64, 64);
        },
        "pixel > 1.0 must be rejected");

    require_throws(
        [&] { (void)trtmc::neomme::preprocess_neomme_image(img.data(), 50, 70, cfg, 4, 64); },
        "exceeding max_patches must fail");

    PreprocessConfig bad_std = cfg;
    bad_std.image_std = {1.0F, 0.0F, 1.0F};
    require_throws([&] { trtmc::neomme::validate_preprocess_config(bad_std); },
                   "zero image_std must be rejected");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--probe")
            return run_probe(argc, argv);
        run_unit_tests();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
