/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/moonshine_streaming/runtime/plugin.cpp"

#include <iostream>

int main() {
    try {
        trtmc::moonshine_streaming::Pipeline pipeline(nullptr, nullptr, nullptr,
                                                      {{"decoder_length", 64}});
        const auto fields = pipeline.task_bindings().at(0).fields;
        if (*trtmc::internal::config_get<int64_t>({}, fields, "max_output_tokens") != 63)
            throw std::runtime_error("Default must reserve a decoder BOS slot");
        const trtmc::internal::ConfigEntry explicit_budget{"max_output_tokens", int64_t{128}};
        if (*trtmc::internal::config_get<int64_t>({&explicit_budget, 1}, fields,
                                                  "max_output_tokens") != 128)
            throw std::runtime_error("Explicit budgets must reach the range validator unchanged");

        nlohmann::json json = {
            {"model", {{"vocab", {{"word", 0}}}}},
            {"added_tokens", {{{"content", "</s>"}, {"id", 1}, {"special", true}}}},
            {"pre_tokenizer", {{"type", "UnusedEncodeOnlyConfiguration"}}},
            {"decoder", {{"type", "ByteLevel"}}}};
        auto serialized = json.dump();
        auto tokenizer =
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        if (tokenizer->decode({0, 1}) != "word")
            throw std::runtime_error("Decode-only configuration must ignore encoding stages");
        json["added_tokens"][0]["id"] = 2147483647;
        serialized = json.dump();
        bool rejected = false;
        try {
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        } catch (const std::exception&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Oversized added-token ID was accepted");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
