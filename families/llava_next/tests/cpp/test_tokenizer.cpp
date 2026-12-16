/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llava_next/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {
using Json = nlohmann::json;
using trtmc::llava_next::make_tokenizer;

void require(bool ok) {
    if (!ok)
        throw std::runtime_error("LLaVA-NeXT tokenizer check failed");
}

Json fixture() {
    auto config = Json::parse(R"({
      "version":"1.0",
      "normalizer":{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},
        {"type":"Replace","pattern":{"String":" "},"content":"▁"}]},
      "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
        {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},
      "pre_tokenizer":null,
      "post_processor":{"type":"TemplateProcessing","single":[
        {"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "special_tokens":{"<s>":{"ids":[1]}}},
      "model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"dropout":null,
        "continuing_subword_prefix":null,"end_of_word_suffix":null,
        "vocab":{"<unk>":0,"<s>":1,"</s>":2,"▁":3,"a":4,"b":5,"ab":6,"abab":7,"▁abab":8},
        "merges":["a b","ab ab","▁ abab"]},
      "added_tokens":[]
    })");
    constexpr std::string_view hex = "0123456789ABCDEF";
    auto& vocab = config["model"]["vocab"];
    for (int i = 0; i < 256; ++i)
        vocab[std::string{'<', '0', 'x', hex[i >> 4], hex[i & 15], '>'}] = i + 9;
    for (const auto& [token, id] : {std::pair{"<s>", 1}, std::pair{"</s>", 2},
                                    std::pair{"<image>", 265}, std::pair{"<pad>", 266}}) {
        config["added_tokens"].push_back({
            {"content", token},
            {"id", id},
            {"normalized", false},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"special", true},
        });
    }
    config["padding"] = {{"strategy", "BatchLongest"},
                         {"direction", "Left"},
                         {"pad_to_multiple_of", nullptr},
                         {"pad_id", 266},
                         {"pad_type_id", 0},
                         {"pad_token", "<pad>"}};
    return config;
}

template <class Mutate>
void reject(const Json& input, Mutate mutate) {
    auto invalid = input;
    mutate(invalid);
    try {
        make_tokenizer(invalid.dump());
    } catch (const std::exception&) {
        return;
    }
    require(false);
}
} // namespace

int main() {
    const auto input = fixture();
    reject(input, [](auto& json) { json["decoder"]["decoders"][3]["start"] = true; });
    reject(input, [](auto& json) { json["decoder"]["decoders"][3]["start"] = 1.0; });
    reject(input,
           [](auto& json) { json["post_processor"]["single"][1]["Sequence"]["type_id"] = 0.0; });
    reject(input,
           [](auto& json) { json["post_processor"]["special_tokens"]["<s>"]["ids"][0] = 1.0; });
    reject(input, [](auto& json) { json["truncation"] = {{"max_length", 4}}; });
    reject(input, [](auto& json) { json["padding"]["strategy"] = {{"Fixed", 4}}; });
    reject(input, [](auto& json) { json["padding"]["pad_to_multiple_of"] = 4; });
    reject(input, [](auto& json) { json["padding"]["pad_id"] = 265; });
    auto tokenizer = make_tokenizer(input.dump());
    std::vector<float> logits(tokenizer->vocabulary_size() + 1, 0);
    logits[6] = 5;
    logits.back() = 100;
    require(trtmc::llava_next::greedy_token({logits.data(), logits.size()},
                                            tokenizer->vocabulary_size()) == 6);
    require(tokenizer->encode("abab<image>abab") == std::vector<int32_t>{1, 8, 265, 8});
    const std::string question = "abab 🌟  a";
    require(tokenizer->decode(tokenizer->encode(question)) == question);
    std::string long_prompt = "abab";
    for (int i = 0; i < 20000; ++i)
        long_prompt += " abab";
    require(tokenizer->encode(long_prompt).size() == 20002);

    bool invalid_utf8_rejected = false;
    try {
        tokenizer->encode(std::string{static_cast<char>(0xC3), 'A'});
    } catch (const std::invalid_argument&) {
        invalid_utf8_rejected = true;
    }
    require(invalid_utf8_rejected);

    reject(input, [](auto& json) {
        json["model"]["vocab"].erase("▁");
        json["model"]["vocab"]["Z"] = 3;
        json["model"]["merges"].erase(2);
    });
    reject(input, [](auto& json) { json["model"]["vocab"]["a"] = 4.5; });
    reject(input, [](auto& json) { json["model"]["vocab"]["a"] = 5; });
    reject(input, [](auto& json) { json["model"]["vocab"]["a"] = uint64_t{1} << 32; });
    reject(input, [](auto& json) {
        auto special = json["added_tokens"][0];
        special["content"] = "<0xC3>";
        special["id"] = json["model"]["vocab"]["<0xC3>"];
        json["added_tokens"].push_back(special);
    });
    reject(input, [](auto& json) {
        auto& vocab = json["model"]["vocab"];
        const auto id = vocab.at("<0xFF>");
        vocab.erase("<0xFF>");
        vocab["unused_byte_piece"] = id;
    });
    reject(input, [](auto& json) { json["added_tokens"][2]["id"] = 266; });
    reject(input, [](auto& json) { json["added_tokens"][2]["content"] = ""; });
    reject(input, [](auto& json) { json["model"]["merges"][0] = "a b c"; });
    reject(input, [](auto& json) { json["model"]["merges"][0] = "a x"; });
    reject(input, [](auto& json) { json["model"]["merges"][0] = "b a"; });
    reject(input, [](auto& json) { json["model"]["merges"][0] = Json::array({"a", "b"}); });
}
