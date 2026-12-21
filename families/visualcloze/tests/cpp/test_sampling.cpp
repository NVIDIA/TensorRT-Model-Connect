/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/visualcloze/runtime/sampling.h"

#include <stdexcept>
int main() {
    trtmc::visualcloze::NoiseStream whole(7), split(7);
    const auto expected = whole.normal(16 * 48 * 96 * 4);
    auto actual = split.normal(16 * 48 * 96);
    auto second = split.normal(16 * 48 * 96), third = split.normal(2304 * 64);
    actual.insert(actual.end(), second.begin(), second.end());
    actual.insert(actual.end(), third.begin(), third.end());
    if (actual != expected)
        throw std::runtime_error("posterior and initial noise must consume one continuous stream");
    return 0;
}
