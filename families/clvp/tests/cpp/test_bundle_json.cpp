/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/bundle_json.h"
#include "families/clvp/runtime/engine_shape.h"

#include <iostream>

int main() {
    using trtmc::clvp::bundle_alpha;
    using trtmc::clvp::bundle_integer;
    using trtmc::clvp::matches_engine_shape;
    using trtmc::clvp::parse_bundle_json;

    if (bundle_integer(parse_bundle_json(R"({"value":160})").at("value"), 160) != 160 ||
        bundle_integer(parse_bundle_json(R"({"value":0})").at("value"), 160) != 0 ||
        bundle_integer(parse_bundle_json(R"({"value":-0})").at("value"), 160) != 0)
        return 1;
    for (std::string input : {
             R"({"value":160.5})",
             R"({"value":4294967456})",
             R"({"value":-1})",
             R"({"value":161})",
             R"({"value":12,"value":13})",
             R"({"value":1,"nested":{"other":0,"other":1}})",
         }) {
        try {
            bundle_integer(parse_bundle_json(input).at("value"), 160);
            std::cerr << "accepted invalid CLVP configuration: " << input << '\n';
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    try {
        const std::string input = std::string(R"({"value":1})") + '\0' + "other";
        parse_bundle_json(input);
        std::cerr << "accepted a null byte\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }
    if (bundle_alpha(parse_bundle_json("1")) != 1.0 ||
        bundle_alpha(parse_bundle_json("0.25")) != 0.25)
        return 1;
    for (std::string_view alpha : {"true", "null", "0", "1.01"}) {
        try {
            bundle_alpha(parse_bundle_json(alpha));
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    if (!matches_engine_shape({1, -1, 1024}, {1, -1, 1024}) ||
        !matches_engine_shape({1, 256, 1024}, {1, -1, 1024}) ||
        matches_engine_shape({1, 256, 512}, {1, -1, 1024}) ||
        matches_engine_shape({1, 0, 1024}, {1, -1, 1024}) ||
        matches_engine_shape({1, 1024}, {1, -1, 1024}))
        return 1;
    return 0;
}
