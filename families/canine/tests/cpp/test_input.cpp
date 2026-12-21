/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/canine/runtime/input.h"

#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

void check(bool condition) {
    if (!condition)
        throw std::runtime_error("CANINE input contract failed");
}

template <typename Fn>
void rejects(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("CANINE accepted invalid input");
}

} // namespace

int main() {
    using trtmc::canine::encode_text;
    using trtmc::canine::prepare_input;
    check(encode_text("é猫🙂", 5) == std::vector<std::int32_t>{57344, 233, 29483, 128578, 57345});
    check(encode_text("A \xC2\xA0\xEE\x80\x83"
                      "B",
                      7) == std::vector<std::int32_t>{57344, 65, 32, 160, 57347, 66, 57345});
    check(encode_text(std::string_view("a\0b", 3), 5) ==
          std::vector<std::int32_t>{57344, 97, 0, 98, 57345});
    rejects([] { encode_text("abc", 4); });
    rejects([] { encode_text("\xC0\x80", 8); });
    rejects([] { encode_text("\xED\xA0\x80", 8); });
    rejects([] { encode_text("\xF4\x90\x80\x80", 8); });
    rejects([] { encode_text("\xF0\x9F", 8); });
    rejects([] { prepare_input({}, 8); });
    rejects([] { prepare_input({0x110000}, 8); });
    const auto short_input = prepare_input({57344, 57345}, 8);
    check(short_input.ids == std::vector<std::int32_t>{57344, 57345, 0, 0});
    check(short_input.mask == std::vector<std::int32_t>{1, 1, 0, 0});
    check(short_input.molecules == std::vector<std::int32_t>{0, 0, 0, 0});

    const auto remainder = prepare_input(std::vector<std::int32_t>(13, 65), 16);
    check(remainder.molecules == std::vector<std::int32_t>{1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    check(remainder.mask == std::vector<std::int32_t>(13, 1));
}
