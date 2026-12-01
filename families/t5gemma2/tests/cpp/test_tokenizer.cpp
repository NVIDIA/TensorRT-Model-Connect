/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/t5gemma2/runtime/plugin.cpp"

#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    const std::string raw =
        R"json({"model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"a":3,"b":4,"ab":5},"merges":[["a","b"]]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}],"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]}}}})json";
    try {
        auto tokenizer = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), true);
        if (tokenizer->encode("ab") != std::vector<int32_t>{2, 5})
            throw std::runtime_error("Encoder BOS or ranked BPE merge mismatch");
        if (tokenizer->decode({2, 5, 1}) != "ab")
            throw std::runtime_error("Decoder special tokens were not filtered");
        if (tokenizer->encode("") != std::vector<int32_t>{2})
            throw std::runtime_error("Empty input must retain the BOS template");
        auto bare = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), false);
        if (!bare->encode("").empty())
            throw std::runtime_error("Empty input without special tokens must stay empty");
        auto merge_config = nlohmann::json::parse(raw);
        merge_config["model"]["vocab"]["!"] = 6;
        merge_config["model"]["vocab"]["a!"] = 7;
        merge_config["model"]["merges"].push_back({"a", "!"});
        merge_config["pre_tokenizer"] = nullptr;
        auto serialized = merge_config.dump();
        auto unsplit = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unsplit->encode("a!") != std::vector<int32_t>{7})
            throw std::runtime_error("An absent pre-tokenizer must permit cross-boundary merges");

        merge_config["pre_tokenizer"] = {
            {"type", "ByteLevel"}, {"use_regex", false}, {"add_prefix_space", false}};
        serialized = merge_config.dump();
        unsplit = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unsplit->encode("a!") != std::vector<int32_t>{7})
            throw std::runtime_error("ByteLevel use_regex=false must permit cross-boundary merges");

        auto unicode_config = nlohmann::json::parse(
            R"({"model":{"vocab":{"▁":0,"é":1,"a":2,"!":3,"a!":4,"Ġ":5,"Ġa":6},"merges":[["a","!"],["Ġ","a"]]},"pre_tokenizer":null,"normalizer":null})");
        serialized = unicode_config.dump();
        auto unicode = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unicode->encode("é") != std::vector<int32_t>{1} ||
            unicode->encode("a!") != std::vector<int32_t>{4})
            throw std::runtime_error(
                "Bare BPE must preserve Unicode without SentencePiece or byte mapping");
        unicode_config["pre_tokenizer"] = {
            {"type", "ByteLevel"}, {"use_regex", false}, {"add_prefix_space", true}};
        serialized = unicode_config.dump();
        auto prefixed = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (prefixed->encode("a") != std::vector<int32_t>{6} ||
            prefixed->encode(" a") != std::vector<int32_t>{6})
            throw std::runtime_error(
                "ByteLevel prefix spaces must apply once without regex splitting");
        const std::string truncated =
            R"({"model":{"vocab":{"Ã":0,"©":1},"merges":[]},"decoder":{"type":"ByteLevel"}})";
        auto bytelevel = trtmc::CreateBpeTokenizer(truncated.data(), truncated.size(), false);
        if (bytelevel->decode({0}) != "\xef\xbf\xbd" || bytelevel->decode({0, 1}) != "é")
            throw std::runtime_error(
                "ByteLevel must replace incomplete UTF-8 after joining tokens");

        const std::string fallback_encoder =
            R"json({"model":{"vocab":{"▁":0,"a":1,"<0xC3>":2,"<0xA9>":3},"merges":[],"byte_fallback":true},"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"}})json";
        auto fallback =
            trtmc::CreateBpeTokenizer(fallback_encoder.data(), fallback_encoder.size(), false);
        if (fallback->encode("é") != std::vector<int32_t>{2, 3} ||
            fallback->encode("a") != std::vector<int32_t>{1})
            throw std::runtime_error("SentencePiece byte fallback must retain known symbols");

        auto bare_config = nlohmann::json::parse(fallback_encoder);
        bare_config["normalizer"] = nullptr;
        bare_config["pre_tokenizer"] = nullptr;
        serialized = bare_config.dump();
        auto bare_fallback = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (bare_fallback->encode("é") != std::vector<int32_t>{2, 3} ||
            bare_fallback->encode("a") != std::vector<int32_t>{1})
            throw std::runtime_error("Bare BPE byte fallback must retain known symbols");

        const auto byte_config = nlohmann::json::parse(
            R"json({"model":{"vocab":{"<0x":0,"41>":1,"<0x41>":2,"<0xC3>":3,"<0xA9>":4,"<0xE2>":5,"<0x82>":6},"merges":[]},"decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]}})json");
        serialized = byte_config.dump();
        auto bytes = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (bytes->decode({0, 1}) != "<0x41>" || bytes->decode({2}) != "A")
            throw std::runtime_error("ByteFallback must preserve original token boundaries");
        if (bytes->decode({3, 4}) != "é" || bytes->decode({3}) != "\xef\xbf\xbd" ||
            bytes->decode({5, 6}) != "\xef\xbf\xbd\xef\xbf\xbd")
            throw std::runtime_error("ByteFallback UTF-8 replacement must match the reference");
        // JSON serialization must succeed even if generation stops mid-character.
        (void)nlohmann::json{{"text", bytes->decode({5, 6})}}.dump();
        trtmc::t5gemma2::Pipeline short_profile(nullptr, nullptr, nullptr,
                                                {{"sequence_length", 2}});
        const auto fields = short_profile.task_bindings().at(0).fields;
        if (*trtmc::internal::config_get<int64_t>({}, fields, "max_new_tokens") != 1)
            throw std::runtime_error("Omitted generation must fit the shortest valid profile");

        trtmc::t5gemma2::Pipeline admission(nullptr, nullptr,
                                            trtmc::CreateBpeTokenizer(raw.data(), raw.size(), true),
                                            {{"sequence_length", 4},
                                             {"hidden_size", 1},
                                             {"vocab_size", 6},
                                             {"pad_id", 0},
                                             {"eos_id", 1}});
        const auto rejected = [&](const trtmc::internal::TextContinuationRequest& input,
                                  const char* diagnostic) {
            try {
                admission.run(input, {});
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(diagnostic) != std::string::npos;
            }
            return false;
        };
        trtmc::internal::TextContinuationRequest input;
        const std::string oversized_prompt(65537, 'a');
        input.prefix = std::string_view(oversized_prompt);
        if (!rejected(input, "65536-byte"))
            throw std::runtime_error("Oversized text must fail before tokenization");
        const std::vector<int32_t> oversized_ids(5, 3);
        input.prefix = trtmc::Span<const int32_t>{oversized_ids.data(), oversized_ids.size()};
        if (!rejected(input, "encoder input"))
            throw std::runtime_error("Oversized IDs must fail before engine execution");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
