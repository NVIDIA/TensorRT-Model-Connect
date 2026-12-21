/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bit/runtime/bundle_config.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::bit {

std::vector<std::string> parse_labels(const std::vector<char>& metadata) {
    if (std::find(metadata.begin(), metadata.end(), '\0') != metadata.end())
        throw std::invalid_argument("BiT-50 runtime config contains a raw NUL byte");
    const auto config = nlohmann::json::parse(metadata.begin(), metadata.end());
    auto labels = config.at("labels").get<std::vector<std::string>>();
    if (labels.size() != kClasses ||
        !std::all_of(labels.begin(), labels.end(), [](const std::string& label) {
            return !label.empty() && label.find('\0') == std::string::npos;
        })) {
        throw std::runtime_error("BiT-50 runtime config needs one valid label per class");
    }
    return labels;
}

} // namespace trtmc::bit
