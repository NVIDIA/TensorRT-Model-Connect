/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "blocklist.h"

#include <stdexcept>
#include <string_view>

int main() {
    const trtmc::cosmos2_5::Blocklist block({"yellow train", "spruce"}, {"red shed"}, {"spruce"});
    block.check("The spruce grows beside a house.");
    block.check("Pine grows beside a house.");
    for (const auto prompt : {"YEllow trains", "y3llow train", "a red sHxed."}) {
        try {
            block.check(prompt);
            throw std::logic_error("Blocklist accepted a prohibited lexical variation");
        } catch (const std::invalid_argument&) {
        }
    }
}
