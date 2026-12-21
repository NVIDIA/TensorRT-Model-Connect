/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longt5/runtime/runtime_config.h"

#include <stdexcept>
#include <string>
#include <string_view>

int main() {
    using trtmc::longt5::parse_runtime_config;
    constexpr std::string_view valid =
        R"({"source_limit":129,"source_slots":256,"target_limit":129,"attention_width":768,)"
        R"("decoder_layers":12,"global_block_size":16,"vocab_size":32128,)"
        R"("decoder_start_token_id":0,"eos_token_id":1,"pad_token_id":0})";
    const auto config = parse_runtime_config(valid);
    if (config.source_limit != 129 || config.source_slots != 256 || config.target_limit != 129)
        throw std::runtime_error("LongT5 runtime config returned incorrect limits");

    for (const auto* replacement : {"128", "256.0", "4294967552", "-256", "true"}) {
        auto input = std::string(valid);
        input.replace(input.find("256"), 3, replacement);
        try {
            (void)parse_runtime_config(input);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("LongT5 accepted a malformed source slot count");
    }
    auto duplicate = std::string(valid);
    duplicate.insert(1, R"("source_limit":129,)");
    try {
        (void)parse_runtime_config(duplicate);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("LongT5 accepted duplicate config fields");
}
