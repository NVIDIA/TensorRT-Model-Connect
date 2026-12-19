/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/big_bird/runtime/config.h"

#include <stdexcept>

int main() {
    using trtmc::big_bird::parse_runtime_limit;
    if (parse_runtime_limit(R"({"max_sequence_length":4096})") != 4096)
        throw std::runtime_error("Runtime config lost the profile limit");
    try {
        (void)parse_runtime_limit(R"({"max_sequence_length":512,"max_sequence_length":4096})");
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("Repeated profile limit was accepted");
}
