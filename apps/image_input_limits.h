/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/control.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::app {
struct ImageInputLimits {
    std::size_t max_pixels = 0;
    std::size_t max_decode_bytes = 0;
};

inline ImageInputLimits image_input_limits(const std::string& bundle_path) {
    const auto positive_size = [](const nlohmann::json& value, const char* name) -> std::size_t {
        if (!value.is_number_unsigned() || value == 0 ||
            value.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument(std::string(name) + " must be a positive integer");
        return value.get<std::size_t>();
    };
    constexpr std::string_view name = "image_input_limits.json";
    const auto bundle = Bundle::open(bundle_path);
    const auto info = bundle.info();
    const auto section =
        std::find_if(info.sections.begin(), info.sections.end(),
                     [&](const BundleSection& value) { return value.name == name; });
    if (section == info.sections.end())
        return {};
    if (section->length > 256)
        throw std::invalid_argument("image input limits section exceeds 256 bytes");
    const auto result = bundle.read_section(name);
    const auto bytes = result.bytes();
    const auto limits = nlohmann::json::parse(bytes.begin(), bytes.end());
    return {
        positive_size(limits.at("max_decoded_pixels"), "max_decoded_pixels"),
        limits.contains("max_decode_bytes")
            ? positive_size(limits.at("max_decode_bytes"), "max_decode_bytes")
            : 0,
    };
}

} // namespace trtmc::app
