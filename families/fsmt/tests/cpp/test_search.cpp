/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fsmt/runtime/bundle_json.h"
#include "families/fsmt/runtime/geometry.h"
#include "families/fsmt/runtime/search.h"

#include <array>
#include <limits>
#include <stdexcept>

using trtmc::fsmt::translate;

int main() {
    const auto valid = trtmc::fsmt::parse_bundle_json(R"({"vocab": 4, "nested": [{"vocab": 7}]})");
    if (valid.at("vocab") != 4)
        return 6;
    for (auto ambiguous : {R"({"vocab": 4, "vocab": 7})", R"({"nested": {"key": 4, "key": 7}})"}) {
        try {
            (void)trtmc::fsmt::parse_bundle_json(ambiguous);
            return 7;
        } catch (const std::invalid_argument&) {
        }
    }

    std::string corrupt = R"({"vocab": 4})";
    corrupt.push_back('\0');
    corrupt += "junk";
    try {
        (void)trtmc::fsmt::parse_bundle_json(corrupt);
        return 8;
    } catch (const std::invalid_argument&) {
    }
    const auto escaped = trtmc::fsmt::parse_bundle_json(R"json({"value": "\u0000"})json");
    if (escaped.at("value").get<std::string>() != std::string(1, '\0'))
        return 9;

    const std::vector<std::int32_t> ids{1, 20, 2, 1};
    if (trtmc::fsmt::source_attention_mask(ids, true) != std::vector<std::int32_t>{1, 1, 1, 1} ||
        trtmc::fsmt::source_attention_mask(ids, false) != std::vector<std::int32_t>{0, 1, 1, 0})
        return 10;
    trtmc::fsmt::require_encoder_geometry({1024, 16}, 1024, 16);
    try {
        trtmc::fsmt::require_encoder_geometry({2, 16}, 1024, 16);
        return 5;
    } catch (const std::invalid_argument&) {
    }

    std::array<float, 6> scores;
    const auto decoder = [&](const std::vector<std::int32_t>& prefix) -> trtmc::Span<const float> {
        if (prefix.front() != 2)
            throw std::logic_error("Missing decoder start token");
        if (prefix.size() == 1)
            scores = {-9, -9, -9, 0, -0.2F, -9};
        else if (prefix.back() == 4)
            scores = {-9, -9, 0, -9, -9, -9};
        else
            scores = {0, 0, -0.1F, 0, 0, 0};
        return {scores.data(), scores.size()};
    };
    if (translate(2, 4, scores.size(), decoder) != std::vector<std::int32_t>{4, 2})
        return 1;
    if (translate(2, 1, scores.size(), decoder) != std::vector<std::int32_t>{2})
        return 2;
    bool rejected = false;
    try {
        (void)translate(2, 4, scores.size(), [&](auto) -> trtmc::Span<const float> {
            scores[0] = std::numeric_limits<float>::infinity();
            return {scores.data(), scores.size()};
        });
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    if (!rejected)
        return 3;

    const auto extreme = [&](const std::vector<std::int32_t>& prefix) -> trtmc::Span<const float> {
        scores.fill(-65536.0F);
        scores[prefix.size() == 1 ? 4 : 2] = 65536.0F;
        return {scores.data(), scores.size()};
    };
    if (translate(2, 4, scores.size(), extreme) != std::vector<std::int32_t>{4, 2})
        return 4;
}
