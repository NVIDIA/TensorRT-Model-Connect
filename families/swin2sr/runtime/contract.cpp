/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swin2sr/runtime/contract.h"

#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>

namespace trtmc::swin2sr {
namespace {

int read_extent(const nlohmann::json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number_integer() || value.get<std::uint64_t>() > kMaxImageSize ||
        value.get<std::uint64_t>() < kMinImageSize)
        throw std::invalid_argument(std::string("swin2sr invalid bundle dimension ") + name);
    return value.get<int>();
}

void validate_binding(const std::vector<TensorInfo>& tensors, const char* name,
                      const std::vector<std::int64_t>& shape, bool is_input) {
    if (tensors.size() != 1 || tensors[0].name != name || tensors[0].dtype != DType::kFloat32 ||
        tensors[0].shape != shape || tensors[0].is_input != is_input)
        throw std::invalid_argument(std::string("swin2sr invalid engine binding ") + name);
}

} // namespace

Geometry parse_geometry(std::string_view text) {
    std::set<std::string> keys;
    const auto reject_duplicates = [&](int, auto event, auto& value) {
        if (event == nlohmann::json::parse_event_t::key &&
            !keys.insert(value.template get<std::string>()).second)
            throw std::invalid_argument("swin2sr duplicate bundle configuration key");
        return true;
    };
    const auto config = nlohmann::json::parse(text, reject_duplicates);
    if (!config.is_object() || config.size() != 2 || !config.contains("input_height") ||
        !config.contains("input_width"))
        throw std::invalid_argument("swin2sr invalid bundle configuration");
    return {read_extent(config, "input_height"), read_extent(config, "input_width")};
}

void validate_bindings(const std::vector<TensorInfo>& inputs,
                       const std::vector<TensorInfo>& outputs, Geometry geometry) {
    geometry.validate();
    const auto height = geometry.padded_height();
    const auto width = geometry.padded_width();
    validate_binding(inputs, "pixel_values", {1, 3, height, width}, true);
    validate_binding(outputs, "reconstruction", {1, 3, kScale * height, kScale * width}, false);
}

} // namespace trtmc::swin2sr
