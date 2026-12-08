/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace trtmc::timesformer {

inline void validate_bundle_config(std::string_view encoded) {
    bool schema_version_seen = false;
    const auto config = nlohmann::json::parse(
        encoded.begin(), encoded.end(),
        [&](int depth, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            if (depth == 1 && event == nlohmann::json::parse_event_t::key) {
                if (schema_version_seen || parsed != "schema_version")
                    throw std::invalid_argument(
                        "timesformer unexpected or repeated runtime metadata key");
                schema_version_seen = true;
            }
            return true;
        });
    if (!config.contains("schema_version") || !config["schema_version"].is_number_unsigned() ||
        config["schema_version"].get<std::uint64_t>() != 1)
        throw std::invalid_argument("timesformer bundle schema version is unsupported");
}

} // namespace trtmc::timesformer
