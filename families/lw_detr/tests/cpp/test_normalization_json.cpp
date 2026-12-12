/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/normalization_json.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<char> bytes(const std::string& text) {
    return {text.begin(), text.end()};
}

template <typename Fn>
void require_invalid(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

} // namespace

int main() {
    const auto ok = trtmc::lw_detr::parse_unique_json(bytes(R"({"a":1,"b":[0.5,0.5,0.5]})"));
    require(ok.at("a").get<int>() == 1, "valid unique JSON parses");
    const auto channels = trtmc::lw_detr::normalization_channels(ok.at("b"));
    require(channels.size() == 3 && std::fabs(channels[0] - 0.5F) < 1e-6F,
            "valid normalization channels");

    require_invalid([&] { trtmc::lw_detr::parse_unique_json(bytes(R"({"a":1,"a":2})")); },
                    "duplicate key must be rejected");
    auto with_nul = bytes(R"({"a":1})");
    with_nul.push_back('\0');
    require_invalid([&] { trtmc::lw_detr::parse_unique_json(with_nul); },
                    "raw NUL byte must be rejected");
    require_invalid([&] { trtmc::lw_detr::parse_unique_json(bytes("[1,2,3]")); },
                    "top-level array must be rejected");
    require_invalid([&] { trtmc::lw_detr::normalization_channels(nlohmann::json::parse("[1,2]")); },
                    "short channel list must be rejected");
    require_invalid(
        [&] { trtmc::lw_detr::normalization_channels(nlohmann::json::parse("[1,true,3]")); },
        "boolean channel must be rejected");
    require_invalid(
        [&] { trtmc::lw_detr::normalization_channels(nlohmann::json::parse("[1e40,1,1]")); },
        "out-of-range float32 channel must be rejected");

    std::cout << "test_lw_detr_normalization_json PASSED\n";
    return 0;
}
