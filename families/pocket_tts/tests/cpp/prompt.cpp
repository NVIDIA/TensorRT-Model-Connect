/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/prompt.h"

#include <iostream>
#include <stdexcept>
#include <tuple>

int main() {
    using trtmc::pocket_tts::prepare_prompt;
    const std::tuple<std::string_view, std::string_view, int> expected[] = {
        {"  hello   world\n", "Hello world.", 2},
        {"we don’t stop:", "We don't stop.", 3},
        {"she said \"go!\"", "She said \"go!\"", 3},
        {"she said \"go\"", "She said \"go\".", 3},
        {"wait --", "Wait.", 1},
        {"ready,", "Ready.", 1},
        {"wait, ]", "Wait.]", 1},
        {"(ready)", "(ready).", 1},
    };
    for (const auto& [input, text, words] : expected) {
        const auto actual = prepare_prompt(input);
        if (actual.text != text || actual.words != words) {
            std::cerr << "Unexpected normalization: " << actual.text << " (" << actual.words
                      << ")\n";
            return 1;
        }
    }

    for (const auto input : {"", " \t\n", "\xFF", "hello\x01"}) {
        try {
            (void)prepare_prompt(input);
            std::cerr << "Accepted an invalid prompt\n";
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
}
