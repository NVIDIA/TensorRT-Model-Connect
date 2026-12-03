/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere2_moe/runtime/unique_json.h"

int main() {
    using trtmc::cohere2_moe::parse_unique_json;
    const auto valid = parse_unique_json(R"({"eos":1,"metadata":[{"eos":2},{"eos":3}]})");
    if (valid.at("eos") != 1 || valid.at("metadata")[1].at("eos") != 3)
        return 1;
    for (const auto* text : {R"({"eos":1,"eos":2})", R"({"nested":[{"id":1,"id":2}]})"}) {
        try {
            (void)parse_unique_json(text);
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    const auto escaped = parse_unique_json(R"({"value":"\u0000"})");
    if (escaped.at("value").get<std::string>() != std::string(1, '\0'))
        return 1;
    for (const std::string suffix : {"", "invalid"}) {
        std::string malformed = R"({"eos":1})";
        malformed.push_back('\0');
        malformed += suffix;
        try {
            (void)parse_unique_json(malformed);
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    return 0;
}
