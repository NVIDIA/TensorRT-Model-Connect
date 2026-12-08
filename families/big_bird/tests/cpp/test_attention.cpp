/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/big_bird/runtime/attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::big_bird::attention_bias;
constexpr float kExcluded = -std::numeric_limits<float>::infinity();

void check(bool okay, const char* reason) {
    if (!okay)
        throw std::runtime_error(reason);
}

void check_matrix(std::size_t size, std::size_t padding) {
    constexpr std::size_t block = 64;
    const std::size_t end = (size - 1) / block;
    std::vector<std::uint8_t> keep(size, 1);
    std::fill(keep.end() - static_cast<std::ptrdiff_t>(padding), keep.end(), 0);
    const auto actual = attention_bias({keep.data(), keep.size()}, {});
    check(actual.size() == size * size, "Unexpected BigBird bias matrix size");
    for (std::size_t row = 0; row < size; ++row) {
        const auto q = row / block;
        std::vector<std::size_t> keys;
        if (q == 1)
            keys = {0, 1, 2, end, 0, 0, 0};
        else if (q == end - 1)
            keys = {0, end - 2, end - 1, end, 0, 0, 0};
        else if (q > 1 && q < end - 1)
            keys = {0, q - 1, q, q + 1, end, 0, 0, 0};
        for (std::size_t col = 0; col < size; ++col) {
            const auto visits = size <= 704 || q == 0 || q == end
                                    ? 1
                                    : std::count(keys.begin(), keys.end(), col / block);
            const float expected =
                visits > 0 && keep[col] ? std::log(static_cast<float>(visits)) : kExcluded;
            if (actual[row * size + col] != expected) {
                throw std::runtime_error("Wrong BigBird bias at " + std::to_string(row) + ", " +
                                         std::to_string(col) + " for size " + std::to_string(size));
            }
        }
    }
}

void check_caller_exclusions() {
    const std::vector<std::uint8_t> keep{1, 1, 0};
    std::vector<std::uint8_t> blocked{
        0, 1, 0, 0, 0, 0, 1, 1, 1,
    };
    const auto masked =
        attention_bias({keep.data(), keep.size()}, {blocked.data(), blocked.size()});
    check(masked[0] == 0 && masked[1] == kExcluded, "Caller exclusion was ignored");
    check(masked[6] == kExcluded && masked[7] == kExcluded && masked[8] == 0,
          "Expected a finite diagonal fallback for an inactive query");

    blocked[0] = 1;
    try {
        (void)attention_bias({keep.data(), keep.size()}, {blocked.data(), blocked.size()});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected rejection when every key of an active query is blocked");
}

} // namespace

int main() {
    for (const std::size_t size : {704, 705, 768, 1024, 4096}) {
        check_matrix(size, 0);
        check_matrix(size, 5);
    }
    check_caller_exclusions();
}
