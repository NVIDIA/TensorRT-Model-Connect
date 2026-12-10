/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/scheduler.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k = trtmc::kandinsky;

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("Kandinsky scheduler check failed");
}

template <typename Error, typename Call>
void check_throws(Call call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Kandinsky scheduler accepted an invalid value");
}
} // namespace

int main() {
    check(k::prior_timesteps(5) == std::vector<int>{999, 749, 500, 250, 0});
    check(k::decoder_timesteps(5) == std::vector<int>{801, 601, 401, 201, 1});
    check(k::prior_step(3.0F, 16.0F, 0.0F, 0.97, 1.0) == 10.0F);
    const auto extreme = std::numeric_limits<float>::max();
    check(k::guided_prediction(-extreme, extreme, 0.75F) == extreme / 2.0F);
    check_throws<std::overflow_error>([=] { k::guided_prediction(-extreme, extreme, 100.0F); });
    check_throws<std::overflow_error>([=] { k::decoder_step(extreme, 0.0F, 0.25, 1.0); });
    check_throws<std::overflow_error>([=] { k::prior_step(extreme, 10.0F, extreme, 0.1, 0.2); });
    check(k::prior_timesteps(27).at(13) == 499);
    check(std::abs(k::prior_step(3.0F, 2.0F, 0.25F, 0.2, 0.5) - 2.3996074F) < 1e-6F);
    for (int count : {1, 1001})
        check_throws<std::invalid_argument>([=] { k::prior_timesteps(count); });
    for (int count : {0, 1000})
        check_throws<std::invalid_argument>([=] { k::decoder_timesteps(count); });
    const auto largest_prior = k::prior_timesteps(1000);
    const auto largest_decoder = k::decoder_timesteps(999);
    for (int index = 0; index < 1000; ++index) {
        check(largest_prior.at(index) == 999 - index);
        if (index < 999)
            check(largest_decoder.at(index) == 999 - index);
    }
    check(std::abs(k::decoder_step(2.0F, 0.0F, 0.25, 1.0) - 4.0F) < 1e-6F);
    k::Noise noise(42);
    check(std::abs(noise.next() - 0.41471976F) < 1e-6F);
}
