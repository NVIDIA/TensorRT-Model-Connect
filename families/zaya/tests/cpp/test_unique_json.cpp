/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/unique_json.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace trtmc::zaya;

    const auto ok = parse_unique_json(R"({"a": 1, "b": {"c": 2}})");
    require(ok.at("a") == 1, "top-level key a");
    require(ok.at("b").at("c") == 2, "nested key c");

    bool threw = false;
    try {
        (void)parse_unique_json(R"({"a": 1, "a": 2})");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "duplicate JSON key must throw");

    threw = false;
    try {
        const std::string with_nul("{\"a\":1}\0", 8);
        (void)parse_unique_json(with_nul);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "raw NUL byte must throw");
    return 0;
}
