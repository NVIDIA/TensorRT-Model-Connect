/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/features.hpp"

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

namespace trtmc::app {
struct DocumentTokenInput {
    std::vector<std::int32_t> token_ids, attention_mask, token_type_ids;
    std::vector<float> boxes;
    DocumentTokensToTokenAndPooledFeaturesRequest view() const {
        return {{token_ids.data(), token_ids.size()},
                {{boxes.data(), boxes.size()}, token_ids.size(), 4},
                {attention_mask.data(), attention_mask.size()},
                {token_type_ids.data(), token_type_ids.size()}};
    }
};

inline DocumentTokenInput document_tokens(const nlohmann::json& input) {
    DocumentTokenInput result;
    auto integers = [](const nlohmann::json& array) {
        if (!array.is_array())
            throw std::invalid_argument("document token fields must be arrays");
        std::vector<std::int32_t> values;
        values.reserve(array.size());
        for (const auto& value : array) {
            if (!value.is_number_integer() ||
                (value.is_number_unsigned() && value.get<std::uint64_t>() > INT32_MAX) ||
                (!value.is_number_unsigned() &&
                 (value.get<std::int64_t>() < INT32_MIN || value.get<std::int64_t>() > INT32_MAX)))
                throw std::invalid_argument("document token fields require signed 32-bit integers");
            values.push_back(value.get<std::int32_t>());
        }
        return values;
    };
    result.token_ids = integers(input.at("token_ids"));
    if (input.contains("attention_mask"))
        result.attention_mask = integers(input.at("attention_mask"));
    if (input.contains("token_type_ids"))
        result.token_type_ids = integers(input.at("token_type_ids"));
    const auto& boxes = input.at("boxes");
    if (!boxes.is_array() || boxes.size() != result.token_ids.size())
        throw std::invalid_argument("document boxes must match token count");
    for (const auto& box : boxes) {
        if (!box.is_array() || box.size() != 4)
            throw std::invalid_argument("document boxes require four XYXY coordinates");
        for (const auto& coordinate : box) {
            if (!coordinate.is_number())
                throw std::invalid_argument("non-numeric document box coordinate");
            result.boxes.push_back(coordinate.get<float>());
        }
    }
    return result;
}
} // namespace trtmc::app
