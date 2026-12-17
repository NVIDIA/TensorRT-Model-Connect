/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/donut/runtime/image_preprocess.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::donut {

inline constexpr std::size_t kClassCount = 22;
inline constexpr char kVocabularyId[] = "hsarfraz/donut-irs-tax-docs-classifier";

inline std::vector<std::string> parse_labels(std::string_view bytes) {
    if (bytes.find('\0') != std::string_view::npos)
        throw std::runtime_error("Donut runtime metadata contains a raw NUL byte");
    std::unordered_set<std::string> keys;
    const auto spec = nlohmann::json::parse(
        bytes.begin(), bytes.end(),
        [&keys](int depth, nlohmann::json::parse_event_t event, nlohmann::json& value) {
            if (depth == 1 && event == nlohmann::json::parse_event_t::key &&
                !keys.insert(value.get<std::string>()).second)
                throw std::runtime_error("Donut runtime metadata contains a duplicate key");
            return true;
        });
    if (!spec.is_object() || spec.size() != 4)
        throw std::runtime_error("Donut runtime metadata must have four fields");

    const auto& height = spec.at("height");
    const auto& width = spec.at("width");
    if (!height.is_number_unsigned() || height.get<std::uint64_t>() != kImageHeight ||
        !width.is_number_unsigned() || width.get<std::uint64_t>() != kImageWidth ||
        spec.at("vocabulary_id") != kVocabularyId)
        throw std::runtime_error("Donut bundle has invalid image size or class vocabulary");

    auto labels = spec.at("labels").get<std::vector<std::string>>();
    const std::unordered_set<std::string> unique(labels.begin(), labels.end());
    if (labels.size() != kClassCount || unique.size() != kClassCount ||
        std::any_of(labels.begin(), labels.end(), [](const auto& label) {
            return label.empty() || label.find('\0') != std::string::npos;
        }))
        throw std::runtime_error("Donut bundle must declare 22 distinct class names");
    return labels;
}

} // namespace trtmc::donut
