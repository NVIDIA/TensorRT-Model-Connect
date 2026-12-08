/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bit/runtime/bundle_config.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int main() {
    std::string json = "{\"labels\":[\"first\"";
    for (int i = 1; i < trtmc::bit::kClasses; ++i)
        json += ",\"label\"";
    json += "]}";
    std::vector<char> bytes(json.begin(), json.end());
    const auto labels = trtmc::bit::parse_labels(bytes);
    if (labels.size() != trtmc::bit::kClasses || labels.front() != "first")
        return 1;

    bytes.push_back('\0');
    bytes.push_back('x');
    try {
        (void)trtmc::bit::parse_labels(bytes);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("NUL") == std::string_view::npos ? 2 : 0;
    }
    return 3;
}
