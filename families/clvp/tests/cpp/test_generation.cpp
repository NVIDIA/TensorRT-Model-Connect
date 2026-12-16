/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/generation.h"

#include <algorithm>
#include <iostream>

int main() {
    constexpr std::size_t max_codes = 256;
    for (const std::int32_t final_code : {8193, 17}) {
        std::size_t calls = 0;
        bool history_matches = true;
        const auto codes = trtmc::clvp::generate_codes(max_codes, [&](const auto& history) {
            ++calls;
            history_matches &= history.size() == calls && history.front() == 8192;
            return calls == max_codes + 1 ? final_code : 17;
        });
        if (!history_matches || calls != max_codes + 1) {
            std::cerr << "Decoder did not see BOS followed by the full acoustic budget\n";
            return 1;
        }
        if (final_code == 8193) {
            if (codes.size() != max_codes ||
                !std::all_of(codes.begin(), codes.end() - 3,
                             [](auto code) { return code == 17; }) ||
                codes[max_codes - 3] != 45 || codes[max_codes - 2] != 45 ||
                codes[max_codes - 1] != 248) {
                std::cerr << "EOS at the acoustic budget did not finish the candidate\n";
                return 1;
            }
        } else if (!codes.empty()) {
            std::cerr << "Decoder accepted an acoustic code beyond the budget\n";
            return 1;
        }
    }
    return 0;
}
