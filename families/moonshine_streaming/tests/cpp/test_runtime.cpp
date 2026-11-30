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

        const std::vector<trtmc::TensorInfo> declared{{"input_ids", {64}, trtmc::DType::kInt32}};
        trtmc::moonshine_streaming::require_inputs(declared, declared);
        bool mismatched = false;
        try {
            trtmc::moonshine_streaming::require_inputs({{"input_ids", {256}, trtmc::DType::kInt32}},
                                                       declared);
        } catch (const std::runtime_error& error) {
            mismatched = std::string(error.what()).find("profile mismatch") != std::string::npos;
        }
        if (!mismatched)
            throw std::runtime_error("Mismatched plan shape was accepted");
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
        json["added_tokens"][0]["id"] = 2;
        serialized = json.dump();
        bool rejected = false;
        try {
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()).find("model vocabulary") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("Oversized added-token ID was accepted");
        json["model"]["vocab"] = {{"word", 0}, {"tail", 2}};
        json["added_tokens"][0]["id"] = 1;
        serialized = json.dump();
        tokenizer = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 3, true);
        if (tokenizer->decode({0, 2}) != "wordtail")
            throw std::runtime_error("Sparse ID lost");
        for (const auto& invalid :
             {nlohmann::json(0.5), nlohmann::json(4294967296ULL), nlohmann::json(-1)}) {
            json["added_tokens"][0]["id"] = invalid;
            serialized = json.dump();
            bool caught = false;
            try {
                trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 3, true);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            if (!caught)
                throw std::runtime_error("Invalid token ID accepted");
        }
        if (trtmc::moonshine_streaming::frame_count(INT32_MAX, 1) != 536870912)
            throw std::runtime_error("Frame count overflow");
        bool caught = false;
        try {
            trtmc::moonshine_streaming::Pipeline bad(nullptr, nullptr, nullptr,
                                                     {{"decoder_length", 4294967360ULL}});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught)
            throw std::runtime_error("Narrowed decoder length accepted");
        json = {{"model", {{"vocab", {{"<0xC3>", 0}, {"<0xA9>", 1}}}}},
                {"decoder",
                 {{"type", "Sequence"},
                  {"decoders", {{{"type", "ByteFallback"}}, {{"type", "Fuse"}}}}}}};
        serialized = json.dump();
        tokenizer = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        if (tokenizer->decode({0}) != "\xEF\xBF\xBD" || tokenizer->decode({0, 1}) != "\xC3\xA9")
            throw std::runtime_error("Invalid UTF-8 fallback result");
        nlohmann::json(tokenizer->decode({0})).dump();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
