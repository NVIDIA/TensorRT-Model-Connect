/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mellum/runtime/bpe_tokenizer.cpp"

#include <iostream>

int main() {
    try {
        if (trtmc::pretok::is_letter(U'،') || trtmc::pretok::is_letter(U'١') ||
            !trtmc::pretok::is_letter(U'ب') || !trtmc::pretok::is_letter(U'a'))
            throw std::runtime_error("Arabic punctuation and numbers must not be letters");
        for (const std::string input : {std::string("\xe2", 1), std::string("\xf0\x9f", 2)}) {
            const char* cursor = input.data();
            if (trtmc::read_utf8(cursor, cursor + input.size()) != 0xfffd)
                throw std::runtime_error("Truncated UTF-8 must reach replacement handling");
        }
        nlohmann::json json = {
            {"model", {{"vocab", {{"Ã", 0}}}, {"merges", nlohmann::json::array()}}},
            {"decoder", {{"type", "ByteLevel"}}}};
        auto serialized = json.dump();
        auto tokenizer = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        const std::vector<int32_t> ids{0};
        const auto text = tokenizer->decode(ids);
        if (text != "\xef\xbf\xbd")
            throw std::runtime_error("An incomplete generated character must become U+FFFD");
        const auto output = nlohmann::json{{"text", text}, {"token_ids", ids}}.dump();
        if (nlohmann::json::parse(output).at("token_ids") != ids)
            throw std::runtime_error("JSON output must retain the generated IDs");
        json["added_tokens"] = {{{"content", "missing-id"}}};
        serialized = json.dump();
        bool rejected = false;
        try {
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        } catch (const std::exception&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("An incomplete added-token record must fail to load");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
