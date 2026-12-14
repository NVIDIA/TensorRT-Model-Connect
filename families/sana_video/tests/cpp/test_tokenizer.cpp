/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_normalization() {
    using trtmc::sana_video::normalize_prompt;
    for (const std::string space :
         {"\x1c", "\x1d", "\x1e", "\x1f", u8"\u0085", u8"\u2007", u8"\u202f"}) {
        if (normalize_prompt(space + u8"ΟΣ" + space) != u8"ος")
            throw std::runtime_error("failed to strip Python whitespace or lowercase final sigma");
    }
    if (normalize_prompt(u8"İ ΟΣΑ") != u8"i\u0307 οσα" ||
        !normalize_prompt(u8"\u2007\u202f").empty())
        throw std::runtime_error("incorrect Unicode lowercase or empty normalization");
    try {
        normalize_prompt("\xff");
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid UTF-8 was accepted");
}

constexpr auto tokenizer_json = R"json({
      "model": {
        "type":"BPE", "unk_token":"<unk>", "byte_fallback":true, "ignore_merges":false,
        "dropout":null, "fuse_unk":true, "continuing_subword_prefix":null, "end_of_word_suffix":null,
        "vocab":{"<pad>":0,"<unused>":1,"<bos>":2,"<unk>":3,"a":4,"b":5,"aa":6,"aab":7,"ab":8,"<0xF0>":9,"<0xE2>":10,"<0x96>":11,"<0x81>":12},
        "merges":[["a","a"],["a","b"],["aa","b"]]
      },
      "normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
      "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<bos>":{"ids":[2]}}
      },
      "added_tokens":[]
    })json";
void check_bpe() {
    const trtmc::sana_video::Tokenizer tokenizer(tokenizer_json);
    if (tokenizer.encode("aaabaab") != std::vector<std::int32_t>{2, 6, 8, 7})
        throw std::runtime_error("wrong merge priority or stale-pair handling");
    if (tokenizer.encode(u8"🦆🎈a🦆") != std::vector<std::int32_t>{2, 3, 4, 3})
        throw std::runtime_error("partial byte fallback must emit a single fused unknown per span");
    const std::vector<std::int32_t> spaced{2, 4, 10, 11, 12, 5};
    if (tokenizer.encode("a b") != spaced || tokenizer.encode("a▁b") != spaced)
        throw std::runtime_error("normalized space must use marker byte fallback");
    auto expected = std::vector<std::int32_t>(8193, 6);
    expected[0] = 2;
    if (tokenizer.encode(std::string(16384, 'a')) != expected)
        throw std::runtime_error("incorrect tie handling at the maximum prompt length");
}

void check_invalid_configuration() {
    using Json = nlohmann::json;
    using trtmc::sana_video::Tokenizer;
    try {
        Tokenizer malformed(std::string(tokenizer_json) + '\0' + "trailing bytes");
        throw std::runtime_error("Gemma tokenizer accepted trailing bytes after a raw NUL");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("raw NUL") == std::string_view::npos)
            throw;
    }
    const auto original = Json::parse(tokenizer_json);
    const auto check = [&](Json bad, std::string_view error_text) {
        try {
            Tokenizer tokenizer(bad.dump());
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find(error_text) != std::string_view::npos)
                return;
            throw;
        }
        throw std::runtime_error("Gemma tokenizer accepted a malformed configuration");
    };
    const Json model_options{{"dropout", 0.5}, {"fuse_unk", false}};
    for (const auto& [option, value] : model_options.items()) {
        auto bad = original;
        bad["model"][option] = value;
        check(bad, option);
    }
    const Json split_options{{"behavior", "Removed"}, {"invert", true}};
    for (const auto& [option, value] : split_options.items()) {
        auto bad = original;
        bad["pre_tokenizer"][option] = value;
        check(bad, option);
    }
    auto bad = original;
    bad["post_processor"]["single"][0]["SpecialToken"]["type_id"] = 0.0;
    check(bad, "single");
    bad = original;
    bad["added_tokens"].push_back({{"content", "<bos>"},
                                   {"id", 2},
                                   {"lstrip", false},
                                   {"rstrip", false},
                                   {"single_word", false},
                                   {"normalized", true}});
    check(bad, "normalized");
    for (const auto& invalid : {Json(4.7), Json(4294967300ULL), Json(-1)}) {
        bad = original;
        bad["model"]["vocab"]["a"] = invalid;
        check(bad, "vocabulary id");
    }
    bad = original;
    bad["model"]["vocab"]["a"] = 3;
    check(bad, "duplicate");
}

} // namespace

int main() {
    try {
        check_normalization();
        check_bpe();
        check_invalid_configuration();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
