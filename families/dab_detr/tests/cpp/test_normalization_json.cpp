/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dab_detr/runtime/normalization_json.h"

#include <string_view>

namespace {

void check_runtime_json() {
    using trtmc::dab_detr::parse_unique_json;
    const std::string valid = R"({"num_classes":91})";
    if (parse_unique_json({valid.begin(), valid.end()}).at("num_classes") != 91)
        throw std::runtime_error("valid runtime JSON changed");

    std::vector<char> malformed(valid.begin(), valid.end());
    malformed.insert(malformed.end(), {'\0', '{', '}'});
    try {
        parse_unique_json(malformed);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("NUL byte") != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("runtime JSON accepted trailing data after a raw NUL");
}

} // namespace

int main() {
    check_runtime_json();
    using trtmc::dab_detr::normalization_channels;
    if (normalization_channels(nlohmann::json::parse("[0, 0.5, 1]")) !=
        std::vector<float>{0.F, 0.5F, 1.F})
        throw std::runtime_error("numeric normalization channels changed");

    for (const auto* malformed : {"[true, 0.5, 1]", "[1e100, 0.5, 1]", "[0.5, -1e100, 1]"}) {
        try {
            normalization_channels(nlohmann::json::parse(malformed));
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("invalid normalization channel was accepted");
    }
}
