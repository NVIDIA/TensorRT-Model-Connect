/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/conditional_detr/runtime/normalization_json.h"

int main() {
    using trtmc::conditional_detr::normalization_channels;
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
