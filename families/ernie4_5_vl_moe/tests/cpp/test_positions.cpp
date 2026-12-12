/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/positions.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace trtmc::ernie4_5_vl_moe;

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

void test_image_positions() {
    const auto media = media_positions(1, 4, 6, 10);
    const std::vector<Position> expected{
        {10, 10, 10}, {10, 10, 11}, {10, 10, 12}, {10, 11, 10}, {10, 11, 11}, {10, 11, 12},
    };
    require(media.tokens == expected, "image positions must traverse merged rows and columns");
    require(media.next == 13, "the following token uses the maximum coordinate plus one");
}

void test_video_positions() {
    const auto media = media_positions(4, 2, 4, 7);
    const std::vector<Position> expected{
        {7, 7, 7},
        {7, 7, 8},
        {8, 7, 7},
        {8, 7, 8},
    };
    require(media.tokens == expected, "two video frames must share one temporal coordinate");
    require(media.next == 9, "video advances using the largest merged axis");
}

void test_malformed_media() {
    for (const auto& grid : {Position{0, 2, 2}, Position{3, 2, 2}, Position{1, 3, 2},
                             Position{1, 2, 0}, Position{1, 262144, 262144}}) {
        bool rejected = false;
        try {
            (void)media_positions(grid[0], grid[1], grid[2], 0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "invalid media grid accepted");
    }
}

void test_rotary_phases() {
    const Position position{131071, 131068, 131069};
    const auto phases = rotary_phases(position, 500000.0F);
    for (std::size_t i = 0; i < phases.size(); ++i) {
        const auto coordinate = i >= 44 ? position[0] : position[1 + i % 2];
        const double expected = double(coordinate) * std::pow(500000.0, -double(i) / 64.0);
        require(std::isfinite(phases[i]), "full-context phases must stay finite");
        require(std::abs(double(phases[i]) - expected) <= 2e-6 * expected,
                "phase must use the official axis allocation and full precision coordinates");
    }
    const auto adjacent = rotary_phases({131071, 131069, 131070}, 500000.0F);
    require(adjacent[0] - phases[0] == 1.0F,
            "FP16 overflow or BF16 rounding must never collapse adjacent positions");
}

} // namespace

int main() {
    try {
        require(greedy_token({1.0F, 2.0F, 2.0F, 9.0F}, 3) == 1,
                "Greedy selection ignores padded vocabulary and keeps the first tie");
        require(!generation_fits(0, 10, 1), "All generated tokens count against context");
        require(generation_fits(1, kPositionLimit, 1), "The last output is not evaluated");
        require(!generation_fits(2, kPositionLimit, 2), "Evaluated tokens need rotary positions");
        test_image_positions();
        test_video_positions();
        test_malformed_media();
        test_rotary_phases();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
