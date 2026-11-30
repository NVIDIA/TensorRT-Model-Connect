/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mellum/runtime/tokenizer.h"
#include "families/mellum/runtime/tokenizer_detail.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main() {
    try {
        if (trtmc::mellum_detail::is_letter(U'،') || trtmc::mellum_detail::is_letter(U'١') ||
            !trtmc::mellum_detail::is_letter(U'ب') || !trtmc::mellum_detail::is_letter(U'a'))
            throw std::runtime_error("Arabic punctuation and numbers must not be letters");
        for (const std::string input : {std::string("\xe2", 1), std::string("\xf0\x9f", 2)}) {
            const char* cursor = input.data();
            if (trtmc::mellum_detail::read_utf8(cursor, cursor + input.size()) != 0xfffd ||
                cursor != input.data() + 1)
                throw std::runtime_error("Truncated UTF-8 must reach replacement handling");
        }
        const std::string boundaries =
            R"({"model":{"type":"BPE","vocab":{"a":0,"Ø":1,"Į":2,"¨":3,"Ù":4,"¡":5,"aØ":6,"aØĮ":7,"aØĮØ":8,"aØĮØ¨":9,"aÙ":10,"aÙ¡":11,"aÙ¡Ø":12,"aÙ¡Ø¨":13},"merges":[["a","Ø"],["aØ","Į"],["aØĮ","Ø"],["aØĮØ","¨"],["a","Ù"],["aÙ","¡"],["aÙ¡","Ø"],["aÙ¡Ø","¨"]]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}})";
        auto mixed = trtmc::CreateBpeTokenizer(boundaries.data(), boundaries.size(), false);
        if (mixed->encode("a،ب") != std::vector<int32_t>{0, 1, 2, 1, 3} ||
            mixed->encode("a١ب") != std::vector<int32_t>{0, 4, 5, 1, 3})
            throw std::runtime_error(
                "Arabic punctuation and digits must preserve mixed-input BPE boundaries");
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
