/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nllb_moe/runtime/bundle_metadata.h"

#include <limits>

int main() {
    using nlohmann::json;
    using trtmc::nllb_moe::checked_dimension;
    if (checked_dimension({{"width", 2048}}, "width") != 2048 ||
        checked_dimension({{"width", 64U}}, "width") != 64)
        return 1;
    for (const auto& invalid : {json(64.5), json(true), json(-1), json("64"),
                                json(std::numeric_limits<uint64_t>::max())}) {
        try {
            static_cast<void>(checked_dimension({{"width", invalid}}, "width"));
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    using trtmc::nllb_moe::parse_metadata;
    const auto good = parse_metadata(R"({"width":2048,"encoder":[{"width":64},{"width":32}]})");
    if (good.at("encoder").size() != 2)
        return 1;
    const std::string suffix = std::string(R"({"width":2048})") + '\0' + "garbage";
    const std::string duplicate = R"({"encoder":[{"width":32,"width":64}]})";
    for (const auto& invalid : {suffix, duplicate}) {
        try {
            static_cast<void>(parse_metadata(invalid));
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    return 0;
}
