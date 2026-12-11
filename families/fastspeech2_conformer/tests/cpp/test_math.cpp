/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fastspeech2_conformer/runtime/pipeline.h"

#include <stdexcept>
int main() {
    trtmc::fastspeech2_conformer::RuntimeConfig config;
    config.max_tokens = 128;
    config.eos_token_id = 77;
    config.lexicon = {{"hello", {26, 2, 8, 34}},
                      {"my", {14, 32}},
                      {"dog", {5, 30, 37}},
                      {"is", {12, 11}},
                      {"cute", {10, 41, 28, 4}}};
    config.punctuation = {{",", 23}, {".", 33}, {"?", 70}, {"!", 72}};
    const std::vector<int32_t> expected{26, 2,  8,  34, 23, 14, 32, 5,  30,
                                        37, 12, 11, 10, 41, 28, 4,  33, 77};
    if (trtmc::fastspeech2_conformer::phonemize("Hello, my dog is cute.", config) != expected)
        return 1;
    for (const char* bad :
         {"", "newword.", "Hello..", "Hello!dog", "Hello 42.", "<hello>", "h\xC3\xA9llo"}) {
        bool rejected = false;
        try {
            trtmc::fastspeech2_conformer::phonemize(bad, config);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
    }
    std::vector<float> hidden(3 * 384);
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = i / 384;
    const auto expanded = trtmc::fastspeech2_conformer::expand_durations(hidden, {2, 0, 3}, 16);
    if (expanded.size() != 5 * 384 || expanded[0] != 0 || expanded[384] != 0 ||
        expanded[768] != 2 || expanded.back() != 2)
        return 1;
    if (trtmc::fastspeech2_conformer::expand_durations(hidden, {0, 0, 0}, 16) != hidden)
        return 1;
    for (auto durations : {std::vector<int32_t>{1, -1, 2}, std::vector<int32_t>{1, 16, 1}}) {
        bool rejected = false;
        try {
            trtmc::fastspeech2_conformer::expand_durations(hidden, durations, 16);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
    }
    return 0;
}
